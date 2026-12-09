"""Durable PostgreSQL SKIP LOCKED background worker for audit, ingest, and eval jobs."""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
from qdrant_client import AsyncQdrantClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.adapters.bge_http_adapter import HttpBgeM3Adapter
from compliance_copilot.adapters.cohere_adapters import CohereRetrievalAdapter
from compliance_copilot.adapters.s3_object_store import S3ObjectStore
from compliance_copilot.adapters.vllm_adapter import resolve_llm_port
from compliance_copilot.audit.auditor import PacketAuditor
from compliance_copilot.config import Settings
from compliance_copilot.db.jobs import ClaimedJob, PostgresJobQueue, StaleLeaseError
from compliance_copilot.db.models import AuditSessionRow, CorpusSnapshotRow
from compliance_copilot.db.session import create_async_engine_from_url, create_session_factory
from compliance_copilot.domain.models import JobType, RetrievalProfile
from compliance_copilot.evals.runner import EvalRunner
from compliance_copilot.ingestion.chunker import HierarchicalChunker
from compliance_copilot.ingestion.corpus_fetcher import CorpusFetcher
from compliance_copilot.ingestion.indexer import CorpusIndexer
from compliance_copilot.ingestion.parser import DoclingParser
from compliance_copilot.observability import configure_logging, init_tracing
from compliance_copilot.ports.llm import LlmPort
from compliance_copilot.ports.object_store import ObjectStore
from compliance_copilot.ports.retrieval_models import EmbeddingRerankPort
from compliance_copilot.retrieval.retriever import HybridRetriever

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOGGER = structlog.get_logger(__name__)


class ComplianceWorker:
    """Claims and executes queued compliance jobs using PostgreSQL FOR UPDATE SKIP LOCKED."""

    def __init__(
        self,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        object_store: ObjectStore,
        qdrant: AsyncQdrantClient,
        retrieval_port: EmbeddingRerankPort | None = None,
        llm_port: LlmPort | None = None,
        worker_id: str | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._object_store = object_store
        self._qdrant = qdrant
        self._retrieval_port = retrieval_port
        self._llm_port = llm_port
        self._worker_id = worker_id or (
            f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        )
        self._repo_root = repo_root or _DEFAULT_REPO_ROOT
        self._queue = PostgresJobQueue(session_factory)

    def _resolve_retrieval_port(self, profile: RetrievalProfile) -> EmbeddingRerankPort:
        if self._retrieval_port is not None and self._retrieval_port.profile == profile:
            return self._retrieval_port
        if profile == RetrievalProfile.COHERE_V3:
            return CohereRetrievalAdapter(self._settings)
        if self._retrieval_port is not None:
            return self._retrieval_port
        return HttpBgeM3Adapter(
            base_url=self._settings.model_service_url, settings=self._settings
        )

    async def _resolve_llm_port(self) -> LlmPort:
        if self._llm_port is not None:
            return self._llm_port
        self._llm_port = await resolve_llm_port(self._settings)
        return self._llm_port

    async def _resolve_snapshot_id(self, explicit: object) -> str:
        if isinstance(explicit, str) and explicit.strip() and explicit.strip() != "auto":
            return explicit.strip()
        async with self._session_factory() as session:
            active_row = await session.scalar(
                select(CorpusSnapshotRow)
                .where(CorpusSnapshotRow.is_active.is_(True))
                .order_by(CorpusSnapshotRow.created_at.desc())
                .limit(1)
            )
            if active_row is not None:
                return active_row.id
        return "snap-v1"

    async def process_job(self, job: ClaimedJob) -> dict[str, Any]:
        """Execute a single claimed job and return its JSON-serializable result."""
        if job.job_type == JobType.PACKET_AUDIT.value:
            session_id = str(job.payload["session_id"])
            profile_raw = str(
                job.payload.get("retrieval_profile")
                or self._settings.default_retrieval_profile.value
            )
            profile = RetrievalProfile(profile_raw)
            snapshot_id = await self._resolve_snapshot_id(job.payload.get("corpus_snapshot_id"))
            retrieval_port = self._resolve_retrieval_port(profile)
            llm_port = await self._resolve_llm_port()
            retriever = HybridRetriever(
                qdrant=self._qdrant,
                model_port=retrieval_port,
                session_factory=self._session_factory,
            )
            auditor = PacketAuditor(
                session_factory=self._session_factory,
                object_store=self._object_store,
                retriever=retriever,
                llm_port=llm_port,
                playbook_version=self._settings.playbook_version,
            )
            report = await auditor.run_audit(
                session_id=session_id,
                corpus_snapshot_id=snapshot_id,
                profile=profile,
                job_id=job.id,
                expected_worker_id=job.worker_id,
                expected_attempts=job.attempts,
            )
            return {
                "report_id": report.report_id,
                "session_id": session_id,
                "corpus_snapshot_id": snapshot_id,
                "overall_verdict": report.overall_verdict.value,
                "finding_count": len(report.findings),
            }

        if job.job_type == JobType.CORPUS_INGEST.value:
            snapshot_label = str(job.payload.get("snapshot_label") or "v1")
            snapshot_id_raw = job.payload.get("snapshot_id")
            resolved_snap_id = (
                str(snapshot_id_raw) if snapshot_id_raw else f"snap-{snapshot_label}"
            )
            profile_raw = str(
                job.payload.get("retrieval_profile")
                or self._settings.default_retrieval_profile.value
            )
            profile = RetrievalProfile(profile_raw)
            manifest_raw = job.payload.get("manifest_path")
            manifest_path = (
                Path(str(manifest_raw))
                if manifest_raw
                else (self._repo_root / "data" / "corpus_manifest.yaml")
            )
            retrieval_port = self._resolve_retrieval_port(profile)
            fetcher = CorpusFetcher(
                settings=self._settings,
                object_store=self._object_store,
                seed_root=self._repo_root,
            )
            indexer = CorpusIndexer(
                fetcher=fetcher,
                parser=DoclingParser(),
                chunker=HierarchicalChunker(max_tokens=384, overlap_tokens=48),
                qdrant=self._qdrant,
                session_factory=self._session_factory,
                manifest_path=manifest_path,
            )
            summary = await indexer.ingest_snapshot(
                snapshot_label=snapshot_label,
                profiles=[retrieval_port],
                snapshot_id=resolved_snap_id,
            )
            return summary.model_dump(mode="json")

        if job.job_type == JobType.EVAL_RUN.value:
            snapshot_id = await self._resolve_snapshot_id(job.payload.get("corpus_snapshot_id"))
            include_drift = bool(job.payload.get("include_drift", False))
            profile_raw = str(
                job.payload.get("retrieval_profile")
                or self._settings.default_retrieval_profile.value
            )
            profile = RetrievalProfile(profile_raw)
            retrieval_port = self._resolve_retrieval_port(profile)
            llm_port = await self._resolve_llm_port()
            runner = EvalRunner(
                settings=self._settings,
                session_factory=self._session_factory,
                qdrant=self._qdrant,
                object_store=self._object_store,
                retrieval_port=retrieval_port,
                llm_port=llm_port,
                repo_root=self._repo_root,
            )
            record = await runner.run_suite(
                corpus_snapshot_id=snapshot_id,
                include_drift=include_drift,
            )
            return {
                "run_id": record.run_id,
                "corpus_snapshot_id": record.corpus_snapshot_id,
                "false_clearance_rate": record.layer2.false_clearance_rate,
                "drift_flip_accuracy": record.drift_flip_accuracy,
            }

        raise ValueError(f"Unsupported job_type: {job.job_type!r}")

    async def run_once(self) -> bool:
        """Claim and execute at most one job; returns True if a job was claimed."""
        job = await self._queue.claim_next(
            worker_id=self._worker_id,
            lease_seconds=self._settings.worker_lease_seconds,
        )
        if job is None:
            return False

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            job_id=job.id,
            job_type=job.job_type,
            worker_id=self._worker_id,
            attempts=job.attempts,
        )
        _LOGGER.info("worker_job_claimed")
        try:
            result = await self.process_job(job)
            completed = await self._queue.complete(
                job.id,
                result=result,
                worker_id=job.worker_id,
                expected_attempts=job.attempts,
            )
            if completed:
                _LOGGER.info("worker_job_completed", result=result)
            else:
                _LOGGER.warning("worker_job_lease_lost_on_complete")
            return True
        except StaleLeaseError as exc:
            _LOGGER.warning("worker_job_stale_lease", error=str(exc))
            return True
        except Exception as exc:
            _LOGGER.exception("worker_job_failed", error=str(exc))
            failed_ack = await self._queue.fail(
                job.id,
                str(exc),
                worker_id=job.worker_id,
                expected_attempts=job.attempts,
            )
            if (
                failed_ack
                and job.job_type == JobType.PACKET_AUDIT.value
                and "session_id" in job.payload
            ):
                session_id = str(job.payload["session_id"])
                async with self._session_factory() as db_sess, db_sess.begin():
                    sess_row = await db_sess.get(AuditSessionRow, session_id)
                    if sess_row is not None and sess_row.status != "completed":
                        sess_row.status = "failed"
                        sess_row.updated_at = datetime.now(UTC)
            return True
        finally:
            structlog.contextvars.clear_contextvars()


async def run_worker_once(worker: ComplianceWorker) -> bool:
    """Execute a single claim-and-process cycle on an existing ComplianceWorker."""
    return await worker.run_once()


async def run_worker_loop(
    worker: ComplianceWorker,
    *,
    poll_interval: float = 1.0,
    stop_event: asyncio.Event | None = None,
    max_iterations: int | None = None,
) -> None:
    """Continuously poll and execute jobs until stop_event is set or max_iterations reached."""
    iterations = 0
    while True:
        if stop_event is not None and stop_event.is_set():
            break
        processed = await worker.run_once()
        iterations += 1
        if max_iterations is not None and iterations >= max_iterations:
            break
        if not processed:
            await asyncio.sleep(max(0.05, poll_interval))


async def run_worker(
    settings: Settings | None = None,
    *,
    once: bool = False,
    poll_interval: float | None = None,
) -> None:
    """Assemble 12-factor dependencies and run the background worker (CLI entrypoint)."""
    active_settings = settings or Settings()
    active_settings.enforce_sovereign_env()
    configure_logging(active_settings.log_level)
    init_tracing(
        "compliance-copilot-worker",
        active_settings.otlp_endpoint,
        sovereign_mode=active_settings.sovereign_mode,
    )

    engine = create_async_engine_from_url(active_settings.database_url)
    session_factory = create_session_factory(engine)
    qdrant = AsyncQdrantClient(
        url=active_settings.qdrant_url,
        api_key=active_settings.qdrant_api_key,
    )
    object_store = S3ObjectStore(
        endpoint_url=active_settings.s3_endpoint_url,
        access_key=active_settings.s3_access_key,
        secret_key=active_settings.s3_secret_key,
        bucket=active_settings.s3_bucket,
        region=active_settings.s3_region,
    )
    llm_port = await resolve_llm_port(active_settings)
    worker = ComplianceWorker(
        settings=active_settings,
        session_factory=session_factory,
        object_store=object_store,
        qdrant=qdrant,
        llm_port=llm_port,
    )

    try:
        if once:
            await run_worker_once(worker)
        else:
            await run_worker_loop(
                worker,
                poll_interval=poll_interval or active_settings.worker_poll_interval_seconds,
            )
    finally:
        await qdrant.close()
        await engine.dispose()


def main(argv: list[str] | None = None) -> None:
    """Synchronous process entrypoint for `python -m compliance_copilot.worker`."""
    parser = argparse.ArgumentParser(description="Compliance Copilot background worker")
    parser.add_argument("--once", action="store_true", help="Process at most one job and exit.")
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Override polling interval in seconds.",
    )
    args = parser.parse_args(argv)
    asyncio.run(run_worker(once=args.once, poll_interval=args.poll_interval))


if __name__ == "__main__":
    main()
