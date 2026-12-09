"""Typer CLI entrypoint (`compliance-cli`) for ingestion, worker, audit, and 3-layer evals."""

from __future__ import annotations

import asyncio
import importlib
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, cast

import typer
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from compliance_copilot.adapters.bge_http_adapter import HttpBgeM3Adapter
from compliance_copilot.adapters.cohere_adapters import CohereRetrievalAdapter
from compliance_copilot.adapters.s3_object_store import S3ObjectStore
from compliance_copilot.adapters.vllm_adapter import resolve_llm_port
from compliance_copilot.audit.auditor import PacketAuditor
from compliance_copilot.audit.schemas import TransactionProfile
from compliance_copilot.audit.session_manager import SessionManager
from compliance_copilot.config import Settings
from compliance_copilot.db.session import create_async_engine_from_url, create_session_factory
from compliance_copilot.domain.models import RetrievalProfile
from compliance_copilot.evals.gate import evaluate_regression_gate
from compliance_copilot.evals.runner import (
    EvalRunner,
    compute_run_diff,
    infer_document_role,
    list_eval_runs,
    load_eval_run,
)
from compliance_copilot.ingestion.chunker import HierarchicalChunker
from compliance_copilot.ingestion.corpus_fetcher import CorpusFetcher
from compliance_copilot.ingestion.indexer import CorpusIndexer
from compliance_copilot.ingestion.parser import DoclingParser
from compliance_copilot.ports.llm import LlmPort
from compliance_copilot.ports.object_store import ObjectStore
from compliance_copilot.ports.retrieval_models import EmbeddingRerankPort
from compliance_copilot.retrieval.retriever import HybridRetriever

app = typer.Typer(
    name="compliance-cli",
    help="Sovereign Canadian Cross-Border Compliance Copilot CLI.",
    no_args_is_help=True,
)
eval_app = typer.Typer(
    name="eval",
    help="3-layer evaluation suite, run diffing, and CI regression gate.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CORPUS_MANIFEST = _REPO_ROOT / "data" / "corpus_manifest.yaml"


@dataclass
class CliRuntime:
    """Assembled 12-factor runtime dependencies for CLI execution."""

    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    qdrant: AsyncQdrantClient
    object_store: ObjectStore
    retrieval_port: EmbeddingRerankPort
    llm_port: LlmPort
    owns_qdrant: bool = True

    async def close(self) -> None:
        if self.owns_qdrant:
            await self.qdrant.close()
        await self.engine.dispose()


def _resolve_retrieval_port(
    settings: Settings,
    profile: RetrievalProfile,
) -> EmbeddingRerankPort:
    if profile == RetrievalProfile.COHERE_V3:
        return CohereRetrievalAdapter(settings)
    return HttpBgeM3Adapter(base_url=settings.model_service_url, settings=settings)


async def _build_runtime(
    settings: Settings,
    profile: RetrievalProfile,
    *,
    need_llm: bool = True,
) -> CliRuntime:
    settings.enforce_sovereign_env()
    retrieval_port = _resolve_retrieval_port(settings, profile)
    llm_port: LlmPort = await resolve_llm_port(settings) if need_llm else await resolve_llm_port(
        settings
    )
    engine = create_async_engine_from_url(settings.database_url)
    session_factory = create_session_factory(engine)
    qdrant = AsyncQdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    object_store = S3ObjectStore(
        endpoint_url=settings.s3_endpoint_url,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
        bucket=settings.s3_bucket,
        region=settings.s3_region,
    )
    return CliRuntime(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        qdrant=qdrant,
        object_store=object_store,
        retrieval_port=retrieval_port,
        llm_port=llm_port,
        owns_qdrant=True,
    )


@app.command("ingest")
def ingest_command(
    profile: Annotated[
        RetrievalProfile,
        typer.Option("--profile", help="Retrieval profile (bge_m3 or cohere_v3)."),
    ] = RetrievalProfile.BGE_M3,
    snapshot_label: Annotated[
        str,
        typer.Option("--snapshot-label", help="Human-readable corpus snapshot label."),
    ] = "v1",
    snapshot_id: Annotated[
        str | None,
        typer.Option(
            "--snapshot-id",
            help="Explicit corpus snapshot ID (defaults to snap-<label>).",
        ),
    ] = None,
    manifest_path: Annotated[
        Path,
        typer.Option("--manifest-path", help="Path to corpus_manifest.yaml."),
    ] = _CORPUS_MANIFEST,
) -> None:
    """Ingest regulatory corpus into Qdrant and PostgreSQL."""
    settings = Settings()
    settings.enforce_sovereign_env()
    resolved_snap_id = snapshot_id or f"snap-{snapshot_label}"

    async def _run() -> None:
        runtime = await _build_runtime(settings, profile)
        try:
            fetcher = CorpusFetcher(
                settings=runtime.settings,
                object_store=runtime.object_store,
                seed_root=_REPO_ROOT,
            )
            indexer = CorpusIndexer(
                fetcher=fetcher,
                parser=DoclingParser(),
                chunker=HierarchicalChunker(max_tokens=384, overlap_tokens=48),
                qdrant=runtime.qdrant,
                session_factory=runtime.session_factory,
                manifest_path=manifest_path,
            )
            summary = await indexer.ingest_snapshot(
                snapshot_label=snapshot_label,
                profiles=[runtime.retrieval_port],
                snapshot_id=resolved_snap_id,
            )
            typer.echo(summary.model_dump_json(indent=2))
        finally:
            await runtime.close()

    asyncio.run(_run())


@app.command("worker")
def worker_command(
    once: bool = typer.Option(
        False, "--once/--no-once", help="Process at most one pending job and exit."
    ),
    poll_interval: float | None = typer.Option(
        None, "--poll-interval", help="Override worker poll interval in seconds."
    ),
) -> None:
    """Run the durable PostgreSQL SKIP LOCKED background worker loop."""
    settings = Settings()
    settings.enforce_sovereign_env()
    worker_mod = importlib.import_module("compliance_copilot.worker")
    run_worker_fn = getattr(worker_mod, "run_worker", None)
    if run_worker_fn is None:
        raise RuntimeError("compliance_copilot.worker.run_worker is not available.")
    asyncio.run(
        run_worker_fn(
            settings=settings,
            once=once,
            poll_interval=poll_interval or settings.worker_poll_interval_seconds,
        )
    )


@app.command("audit")
def audit_command(
    packet_dir: Annotated[
        Path,
        typer.Argument(help="Directory containing deal-packet files."),
    ],
    direction: Annotated[str, typer.Option("--direction", help="import or export.")] = "import",
    product_kind: Annotated[
        str, typer.Option("--product-kind", help="hardware, software, or hybrid.")
    ] = "hybrid",
    origin_country: Annotated[
        str, typer.Option("--origin-country", help="ISO-2 origin country.")
    ] = "US",
    destination_country: Annotated[
        str, typer.Option("--destination-country", help="ISO-2 destination country.")
    ] = "CA",
    cusma_claimed: Annotated[
        bool,
        typer.Option("--cusma-claimed/--no-cusma-claimed", help="Whether CUSMA is claimed."),
    ] = False,
    is_us_origin_item: Annotated[
        bool,
        typer.Option(
            "--is-us-origin-item/--no-us-origin-item",
            help="Whether goods/tech are of US origin (Item 5400).",
        ),
    ] = False,
    end_user_type: Annotated[
        str,
        typer.Option(
            "--end-user-type",
            help="commercial, consumer, government, military, or unknown.",
        ),
    ] = "commercial",
    language: Annotated[str, typer.Option("--language", help="en or fr.")] = "en",
    profile: Annotated[
        RetrievalProfile,
        typer.Option("--profile", help="Retrieval profile (bge_m3 or cohere_v3)."),
    ] = RetrievalProfile.BGE_M3,
    snapshot_id: Annotated[
        str, typer.Option("--snapshot-id", help="Pinned corpus snapshot ID.")
    ] = "snap-v1",
) -> None:
    """Run an isolated deal-packet compliance audit on a local directory."""
    if not packet_dir.is_dir():
        typer.echo(f"Packet directory not found: {packet_dir}", err=True)
        raise typer.Exit(code=1)

    settings = Settings()
    settings.enforce_sovereign_env()
    tx = TransactionProfile(
        direction=cast(Literal["import", "export"], direction),
        product_kind=cast(Literal["hardware", "software", "hybrid"], product_kind),
        origin_country=origin_country,
        destination_country=destination_country,
        cusma_claimed=cusma_claimed,
        is_us_origin_item=is_us_origin_item,
        end_user_type=cast(
            Literal["commercial", "consumer", "government", "military", "unknown"],
            end_user_type,
        ),
        language=cast(Literal["en", "fr"], language),
    )

    async def _run() -> None:
        runtime = await _build_runtime(settings, profile)
        try:
            session_mgr = SessionManager(
                session_factory=runtime.session_factory,
                object_store=runtime.object_store,
            )
            retriever = HybridRetriever(
                qdrant=runtime.qdrant,
                model_port=runtime.retrieval_port,
                session_factory=runtime.session_factory,
            )
            auditor = PacketAuditor(
                session_factory=runtime.session_factory,
                object_store=runtime.object_store,
                retriever=retriever,
                llm_port=runtime.llm_port,
                playbook_version=runtime.settings.playbook_version,
            )
            session_id = f"cli-{uuid.uuid4().hex[:12]}"
            await session_mgr.create_session(
                transaction=tx,
                title=f"CLI Audit: {packet_dir.name}",
                retrieval_profile=profile,
                corpus_snapshot_id=snapshot_id,
                session_id=session_id,
            )
            try:
                files = sorted(p for p in packet_dir.iterdir() if p.is_file())
                if not files:
                    raise RuntimeError(f"No files found in {packet_dir}")
                for fpath in files:
                    raw = fpath.read_bytes()
                    role = infer_document_role(fpath.name)
                    await session_mgr.upload_document(
                        session_id=session_id,
                        filename=fpath.name,
                        raw_bytes=raw,
                        document_role=role,
                    )
                report = await auditor.run_audit(
                    session_id=session_id,
                    corpus_snapshot_id=snapshot_id,
                    profile=profile,
                )
                typer.echo(report.model_dump_json(indent=2))
            finally:
                await session_mgr.delete_session(session_id)
        finally:
            await runtime.close()

    asyncio.run(_run())


@eval_app.command("run")
def eval_run_command(
    profile: Annotated[
        RetrievalProfile,
        typer.Option("--profile", help="Retrieval profile (bge_m3 or cohere_v3)."),
    ] = RetrievalProfile.BGE_M3,
    snapshot_id: Annotated[
        str, typer.Option("--snapshot-id", help="Corpus snapshot ID.")
    ] = "snap-v1",
    include_drift: Annotated[
        bool,
        typer.Option(
            "--include-drift/--no-include-drift",
            help="Also ingest snap-v2 with GEP-45 v2 patch and evaluate drift expectations.",
        ),
    ] = False,
) -> None:
    """Execute the 3-layer golden evaluation suite and persist results to PostgreSQL."""
    settings = Settings()
    settings.enforce_sovereign_env()

    async def _run() -> None:
        runtime = await _build_runtime(settings, profile)
        try:
            runner = EvalRunner(
                settings=runtime.settings,
                session_factory=runtime.session_factory,
                qdrant=runtime.qdrant,
                object_store=runtime.object_store,
                retrieval_port=runtime.retrieval_port,
                llm_port=runtime.llm_port,
                repo_root=_REPO_ROOT,
            )
            record = await runner.run_suite(
                corpus_snapshot_id=snapshot_id,
                include_drift=include_drift,
            )
            typer.echo(record.model_dump_json(indent=2))
        finally:
            await runtime.close()

    asyncio.run(_run())


@eval_app.command("diff")
def eval_diff_command(
    run_a: str | None = typer.Option(
        None, "--run-a", help="Baseline EvalRun ID (defaults to second-latest run)."
    ),
    run_b: str | None = typer.Option(
        None, "--run-b", help="Candidate EvalRun ID (defaults to latest run)."
    ),
) -> None:
    """Compute metric deltas between two persisted evaluation runs."""
    settings = Settings()
    settings.enforce_sovereign_env()

    async def _run() -> None:
        runtime = await _build_runtime(settings, settings.default_retrieval_profile)
        try:
            if run_a is not None and run_b is not None:
                rec_a = await load_eval_run(runtime.session_factory, run_a)
                rec_b = await load_eval_run(runtime.session_factory, run_b)
            else:
                recent = await list_eval_runs(runtime.session_factory, limit=2)
                if len(recent) < 2:
                    typer.echo("At least 2 persisted eval runs are required for diff.", err=True)
                    raise typer.Exit(code=1)
                rec_b = (
                    recent[0]
                    if run_b is None
                    else await load_eval_run(runtime.session_factory, run_b)
                )
                rec_a = (
                    recent[1]
                    if run_a is None
                    else await load_eval_run(runtime.session_factory, run_a)
                )

            if rec_a is None or rec_b is None:
                typer.echo("Requested eval run ID(s) not found.", err=True)
                raise typer.Exit(code=1)

            diff = compute_run_diff(rec_a, rec_b)
            typer.echo(json.dumps(diff, indent=2))
        finally:
            await runtime.close()

    asyncio.run(_run())


@eval_app.command("gate")
def eval_gate_command(
    max_false_clearance: float = typer.Option(
        0.0, "--max-false-clearance", help="Maximum permitted false clearance rate."
    ),
    min_kappa: float = typer.Option(
        0.75, "--min-kappa", help="Minimum Cohen's kappa for Layer 3 judge calibration."
    ),
    max_recall_drop: float = typer.Option(
        0.02, "--max-recall-drop", help="Maximum permitted critical violation recall drop."
    ),
    candidate_id: str | None = typer.Option(
        None, "--candidate-id", help="Candidate EvalRun ID (defaults to latest run)."
    ),
    baseline_id: str | None = typer.Option(
        None, "--baseline-id", help="Baseline EvalRun ID (defaults to previous run if present)."
    ),
) -> None:
    """Evaluate latest EvalRun against regression thresholds; exit non-zero on failure."""
    settings = Settings()
    settings.enforce_sovereign_env()

    async def _run() -> None:
        runtime = await _build_runtime(settings, settings.default_retrieval_profile)
        try:
            recent = await list_eval_runs(runtime.session_factory, limit=2)
            candidate = (
                await load_eval_run(runtime.session_factory, candidate_id)
                if candidate_id is not None
                else (recent[0] if recent else None)
            )
            if candidate is None:
                typer.echo("No candidate eval run found in ledger.", err=True)
                raise typer.Exit(code=1)

            baseline = (
                await load_eval_run(runtime.session_factory, baseline_id)
                if baseline_id is not None
                else (
                    recent[1]
                    if len(recent) >= 2 and recent[1].run_id != candidate.run_id
                    else None
                )
            )

            verdict = evaluate_regression_gate(
                candidate=candidate,
                baseline=baseline,
                max_false_clearance=max_false_clearance,
                min_kappa=min_kappa,
                max_recall_drop=max_recall_drop,
            )
            typer.echo(verdict.model_dump_json(indent=2))
            if not verdict.passed:
                raise typer.Exit(code=1)
        finally:
            await runtime.close()

    asyncio.run(_run())
