"""Wave 6 TDD Tests (Task 9): Stateless FastAPI Service, HTMX Workbench, Eval Diff UI & Worker."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from httpx import ASGITransport
from qdrant_client import AsyncQdrantClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.adapters.bge_http_adapter import DeterministicFakeRetrievalAdapter
from compliance_copilot.adapters.s3_object_store import InMemoryObjectStore
from compliance_copilot.adapters.vllm_adapter import DeterministicFallbackLlmAdapter
from compliance_copilot.config import UPL_DISCLAIMER_TEXT, Settings, SovereigntyViolationError
from compliance_copilot.db.models import (
    AuditFindingRow,
    AuditReportRow,
    AuditSessionRow,
    EvalCaseResultRow,
    EvalRunRow,
    JobRow,
    QaTurnRow,
    SessionDocumentRow,
)
from compliance_copilot.domain.models import (
    JobStatus,
    JobType,
    RetrievalProfile,
    SovereignMode,
    VerdictStatus,
)
from compliance_copilot.evals.layer1_retrieval import Layer1Metrics
from compliance_copilot.evals.layer2_decisions import Layer2Metrics
from compliance_copilot.evals.layer3_qa_judge import Layer3Metrics
from compliance_copilot.ingestion import (
    CorpusFetcher,
    CorpusIndexer,
    DoclingParser,
    HierarchicalChunker,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "corpus_manifest.yaml"


async def _seed_corpus(
    session_factory: async_sessionmaker[AsyncSession],
    qdrant: AsyncQdrantClient,
    object_store: InMemoryObjectStore,
    snapshot_id: str = "snap-v1",
) -> DeterministicFakeRetrievalAdapter:
    settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
    fetcher = CorpusFetcher(settings=settings, object_store=object_store, seed_root=REPO_ROOT)
    adapter = DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3)
    indexer = CorpusIndexer(
        fetcher=fetcher,
        parser=DoclingParser(),
        chunker=HierarchicalChunker(max_tokens=384, overlap_tokens=48),
        qdrant=qdrant,
        session_factory=session_factory,
        manifest_path=MANIFEST_PATH,
    )
    await indexer.ingest_snapshot(
        snapshot_label=snapshot_id,
        profiles=[adapter],
        snapshot_id=snapshot_id,
    )
    return adapter


class _UnhealthyRetrievalAdapter(DeterministicFakeRetrievalAdapter):
    async def healthcheck(self) -> bool:
        return False


def _sample_packet_files() -> list[tuple[str, tuple[str, bytes, str]]]:
    pkt_dir = REPO_ROOT / "data" / "evals" / "packets" / "case-05-cbsa-omitted-royalty"
    contract_md = (pkt_dir / "contract.md").read_bytes()
    invoice_md = (pkt_dir / "commercial_invoice.md").read_bytes()
    return [
        ("files", ("contract.md", contract_md, "text/markdown")),
        ("files", ("commercial_invoice.md", invoice_md, "text/markdown")),
    ]


class TestHealthAndDisclaimer:
    async def test_healthz_and_readyz_healthy_and_degraded_with_disclaimer(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        from compliance_copilot.api.app import UPL_DISCLAIMER_HEADER, create_app

        settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
        store = InMemoryObjectStore()
        qdrant = AsyncQdrantClient(":memory:")
        model_port = DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3)
        llm_port = DeterministicFallbackLlmAdapter()

        try:
            app = create_app(
                settings,
                session_factory=db_session_factory,
                object_store=store,
                qdrant=qdrant,
                model_port=model_port,
                llm_port=llm_port,
            )
            async with httpx.AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                hz = await client.get("/healthz")
                assert hz.status_code == 200
                assert hz.json()["status"] == "ok"
                assert hz.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER

                rz = await client.get("/readyz")
                assert rz.status_code == 200
                body = rz.json()
                assert body["status"] == "ready"
                assert body["checks"]["postgres"] is True
                assert body["checks"]["qdrant"] is True
                assert body["checks"]["object_store"] is True
                assert body["checks"]["model_service"] is True
                assert rz.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER

                home = await client.get("/")
                assert home.status_code == 200
                assert UPL_DISCLAIMER_TEXT in home.text
                assert home.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER

            degraded_app = create_app(
                settings,
                session_factory=db_session_factory,
                object_store=store,
                qdrant=qdrant,
                model_port=_UnhealthyRetrievalAdapter(RetrievalProfile.BGE_M3),
                llm_port=llm_port,
            )
            async with httpx.AsyncClient(
                transport=ASGITransport(app=degraded_app),
                base_url="http://testserver",
            ) as client:
                rz_bad = await client.get("/readyz")
                assert rz_bad.status_code == 503
                assert rz_bad.json()["status"] == "degraded"
                assert rz_bad.json()["checks"]["model_service"] is False
                assert rz_bad.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER
        finally:
            await qdrant.close()


class TestAuditWorkflowAndPurge:
    async def test_submit_worker_audit_qa_ui_and_rf2_delete_purge(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        from compliance_copilot.api.app import UPL_DISCLAIMER_HEADER, create_app
        from compliance_copilot.worker import ComplianceWorker

        settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
        store = InMemoryObjectStore()
        qdrant = AsyncQdrantClient(":memory:")
        llm_port = DeterministicFallbackLlmAdapter()

        try:
            model_port = await _seed_corpus(
                db_session_factory, qdrant, store, snapshot_id="snap-v1"
            )
            points_before = (
                await qdrant.count(collection_name=model_port.collection_name, exact=True)
            ).count
            assert points_before > 0

            app = create_app(
                settings,
                session_factory=db_session_factory,
                object_store=store,
                qdrant=qdrant,
                model_port=model_port,
                llm_port=llm_port,
            )

            async with httpx.AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # 1. Submit packet -> 202 Accepted + queued job + ObjectStore isolation
                resp = await client.post(
                    "/api/v1/sessions",
                    data={
                        "title": "Royalty Undervaluation Packet",
                        "direction": "import",
                        "product_kind": "hybrid",
                        "origin_country": "US",
                        "destination_country": "CA",
                        "cusma_claimed": "false",
                        "is_us_origin_item": "true",
                        "end_user_type": "commercial",
                        "language": "en",
                        "retrieval_profile": "bge_m3",
                        "corpus_snapshot_id": "snap-v1",
                    },
                    files=_sample_packet_files(),
                )
                assert resp.status_code == 202
                assert resp.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER
                submitted = resp.json()
                session_id = submitted["session_id"]
                job_id = submitted["job_id"]
                assert submitted["status"] == "queued"

                stored_keys = await store.list_prefix(f"sessions/{session_id}/")
                assert len(stored_keys) == 2

                # Check HTMX polling partial while still queued
                ui_queued = await client.get(f"/ui/sessions/{session_id}/status")
                assert ui_queued.status_code == 200
                assert "queued" in ui_queued.text.lower()
                assert ui_queued.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER

                # 2. Run worker once -> executes PacketAuditor with zero Qdrant growth
                worker = ComplianceWorker(
                    settings=settings,
                    session_factory=db_session_factory,
                    object_store=store,
                    qdrant=qdrant,
                    retrieval_port=model_port,
                    llm_port=llm_port,
                    repo_root=REPO_ROOT,
                )
                processed = await worker.run_once()
                assert processed is True
                idle = await worker.run_once()
                assert idle is False

                points_after = (
                    await qdrant.count(collection_name=model_port.collection_name, exact=True)
                ).count
                assert points_after == points_before

                # Verify job row completed
                async with db_session_factory() as db_sess:
                    job_row = await db_sess.get(JobRow, job_id)
                    assert job_row is not None
                    assert job_row.status == JobStatus.COMPLETED.value

                # 3. GET /api/v1/sessions/{session_id}
                detail_resp = await client.get(f"/api/v1/sessions/{session_id}")
                assert detail_resp.status_code == 200
                detail = detail_resp.json()
                assert detail["status"] == "completed"
                assert detail["latest_report"] is not None
                assert detail["latest_report"]["overall_verdict"] == VerdictStatus.FAIL.value
                assert len(detail["latest_report"]["findings"]) >= 1

                # 4. GET /ui/sessions/{session_id}/status renders 4-state verdict cards + citations
                ui_done = await client.get(f"/ui/sessions/{session_id}/status")
                assert ui_done.status_code == 200
                assert "FAIL" in ui_done.text
                assert "D13-11-6" in ui_done.text or "D13-4-7" in ui_done.text
                assert UPL_DISCLAIMER_TEXT in ui_done.text

                # 5. Scoped Q&A (JSON + HTMX fragment)
                qa_json_resp = await client.post(
                    f"/api/v1/sessions/{session_id}/qa",
                    json={"question": "Why did software royalty trigger a CBSA valuation failure?"},
                )
                assert qa_json_resp.status_code == 200
                qa_body = qa_json_resp.json()
                assert qa_body["session_id"] == session_id
                assert len(qa_body["tool_steps"]) <= 3
                assert len(qa_body["citations"]) >= 1
                assert qa_json_resp.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER

                qa_htmx_resp = await client.post(
                    f"/api/v1/sessions/{session_id}/qa",
                    data={"question": "What remediation is needed on CI1?"},
                    headers={"HX-Request": "true"},
                )
                assert qa_htmx_resp.status_code == 200
                assert "What remediation is needed on CI1?" in qa_htmx_resp.text

                # 6. RF-2 Hard Delete across ObjectStore & Postgres -> 404 on reload
                del_resp = await client.delete(f"/api/v1/sessions/{session_id}")
                assert del_resp.status_code == 200
                assert del_resp.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER

                assert await store.list_prefix(f"sessions/{session_id}/") == []
                async with db_session_factory() as db_sess:
                    assert await db_sess.get(AuditSessionRow, session_id) is None
                    doc_cnt = await db_sess.scalar(
                        select(func.count()).select_from(SessionDocumentRow).where(
                            SessionDocumentRow.session_id == session_id
                        )
                    )
                    rep_cnt = await db_sess.scalar(
                        select(func.count()).select_from(AuditReportRow).where(
                            AuditReportRow.session_id == session_id
                        )
                    )
                    find_cnt = await db_sess.scalar(
                        select(func.count()).select_from(AuditFindingRow).where(
                            AuditFindingRow.session_id == session_id
                        )
                    )
                    qa_cnt = await db_sess.scalar(
                        select(func.count()).select_from(QaTurnRow).where(
                            QaTurnRow.session_id == session_id
                        )
                    )
                    assert doc_cnt == 0
                    assert rep_cnt == 0
                    assert find_cnt == 0
                    assert qa_cnt == 0

                reload_api = await client.get(f"/api/v1/sessions/{session_id}")
                assert reload_api.status_code == 404
                assert reload_api.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER

                reload_ui = await client.get(f"/ui/sessions/{session_id}/status")
                assert reload_ui.status_code == 404
        finally:
            await qdrant.close()

    async def test_submit_with_transaction_profile_json_and_htmx(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        from compliance_copilot.api.app import create_app

        settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
        store = InMemoryObjectStore()
        qdrant = AsyncQdrantClient(":memory:")
        app = create_app(
            settings,
            session_factory=db_session_factory,
            object_store=store,
            qdrant=qdrant,
            model_port=DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3),
            llm_port=DeterministicFallbackLlmAdapter(),
        )
        try:
            async with httpx.AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                tx_json = json.dumps(
                    {
                        "direction": "export",
                        "product_kind": "software",
                        "origin_country": "CA",
                        "destination_country": "DE",
                        "cusma_claimed": False,
                        "is_us_origin_item": False,
                        "end_user_type": "commercial",
                        "language": "fr",
                    }
                )
                resp = await client.post(
                    "/api/v1/sessions",
                    data={
                        "title": "HTMX Export Check",
                        "transaction_profile": tx_json,
                        "retrieval_profile": "bge_m3",
                    },
                    files=_sample_packet_files()[:1],
                    headers={"HX-Request": "true"},
                )
                assert resp.status_code == 202
                assert "HTMX Export Check" in resp.text
                assert "hx-get" in resp.text
        finally:
            await qdrant.close()


class TestWorkerOtherJobs:
    async def test_worker_handles_corpus_ingest_and_unknown_job_type(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        from compliance_copilot.db.jobs import PostgresJobQueue
        from compliance_copilot.worker import ComplianceWorker

        settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
        store = InMemoryObjectStore()
        qdrant = AsyncQdrantClient(":memory:")
        model_port = DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3)
        llm_port = DeterministicFallbackLlmAdapter()

        try:
            queue = PostgresJobQueue(db_session_factory)
            ingest_job_id = await queue.enqueue(
                JobType.CORPUS_INGEST,
                {"snapshot_label": "v1", "snapshot_id": "snap-v1"},
            )
            bad_job_id = await queue.enqueue(
                "unsupported_job",
                {"foo": "bar"},
            )

            worker = ComplianceWorker(
                settings=settings,
                session_factory=db_session_factory,
                object_store=store,
                qdrant=qdrant,
                retrieval_port=model_port,
                llm_port=llm_port,
                repo_root=REPO_ROOT,
            )
            assert await worker.run_once() is True
            assert await worker.run_once() is True
            assert await worker.run_once() is False

            async with db_session_factory() as db_sess:
                j_ok = await db_sess.get(JobRow, ingest_job_id)
                j_bad = await db_sess.get(JobRow, bad_job_id)
                assert j_ok is not None
                assert j_ok.status == JobStatus.COMPLETED.value
                assert j_ok.result is not None
                assert j_ok.result["document_count"] == 17

                assert j_bad is not None
                assert j_bad.status == JobStatus.FAILED.value
                assert j_bad.error_message is not None
        finally:
            await qdrant.close()


class TestEvalEndpointsAndDashboard:
    async def test_eval_runs_diff_and_ui_dashboard(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        from compliance_copilot.api.app import UPL_DISCLAIMER_HEADER, create_app

        now = datetime.now(UTC)
        run_a_id = "eval-bge-v1"
        run_b_id = "eval-cohere-v2"

        l1_a = Layer1Metrics(
            recall_at_5=0.82,
            recall_at_10=0.91,
            ndcg_at_10=0.86,
            xref_completeness=0.90,
            fr_en_recall_delta=-0.04,
        )
        l2_a = Layer2Metrics(
            false_clearance_rate=0.0,
            critical_violation_recall=0.95,
            omission_recall=1.0,
            verdict_macro_f1=0.92,
            abstention_f1=0.93,
            citation_verification_rate=1.0,
        )
        l3_a = Layer3Metrics(
            groundedness_rate=0.90,
            completeness_rate=0.85,
            actionability_rate=0.88,
            judge_calibration_kappa=0.82,
        )

        l1_b = Layer1Metrics(
            recall_at_5=0.88,
            recall_at_10=0.95,
            ndcg_at_10=0.90,
            xref_completeness=1.0,
            fr_en_recall_delta=-0.01,
        )
        l2_b = Layer2Metrics(
            false_clearance_rate=0.0,
            critical_violation_recall=1.0,
            omission_recall=1.0,
            verdict_macro_f1=0.96,
            abstention_f1=1.0,
            citation_verification_rate=1.0,
        )
        l3_b = Layer3Metrics(
            groundedness_rate=0.95,
            completeness_rate=0.90,
            actionability_rate=0.92,
            judge_calibration_kappa=0.86,
        )

        async with db_session_factory() as db_sess, db_sess.begin():
            db_sess.add(
                EvalRunRow(
                    id=run_a_id,
                    suite_name="golden_suite_v1",
                    git_sha="aaa1111",
                    dirty_worktree=False,
                    corpus_snapshot_id="snap-v1",
                    corpus_snapshot_hash="hash-v1",
                    playbook_version="v1",
                    retrieval_profile=RetrievalProfile.BGE_M3.value,
                    llm_model="deterministic-fallback-v1",
                    layer1_metrics_json=l1_a.model_dump(mode="json"),
                    layer2_metrics_json=l2_a.model_dump(mode="json"),
                    layer3_metrics_json=l3_a.model_dump(mode="json"),
                    drift_flip_accuracy=1.0,
                    stage_latencies_summary_json={
                        "total_ms": {"p50_ms": 40.0, "p95_ms": 75.0, "mean_ms": 45.0}
                    },
                    total_tokens=0,
                    estimated_cost_usd=0.0,
                    created_at=now - timedelta(minutes=10),
                )
            )
            db_sess.add(
                EvalRunRow(
                    id=run_b_id,
                    suite_name="golden_suite_v1",
                    git_sha="bbb2222",
                    dirty_worktree=False,
                    corpus_snapshot_id="snap-v2",
                    corpus_snapshot_hash="hash-v2",
                    playbook_version="v1",
                    retrieval_profile=RetrievalProfile.COHERE_V3.value,
                    llm_model="command-a-03-2025",
                    layer1_metrics_json=l1_b.model_dump(mode="json"),
                    layer2_metrics_json=l2_b.model_dump(mode="json"),
                    layer3_metrics_json=l3_b.model_dump(mode="json"),
                    drift_flip_accuracy=1.0,
                    stage_latencies_summary_json={
                        "total_ms": {"p50_ms": 55.0, "p95_ms": 95.0, "mean_ms": 60.0}
                    },
                    total_tokens=1200,
                    estimated_cost_usd=0.02,
                    created_at=now,
                )
            )
            db_sess.add(
                EvalCaseResultRow(
                    id=f"{run_b_id}::case-01",
                    eval_run_id=run_b_id,
                    case_id="case-01-gep45-drift",
                    language="en",
                    predicted_verdict=VerdictStatus.FAIL.value,
                    expected_verdict=VerdictStatus.FAIL.value,
                    false_clearance=False,
                    retrieval_recall_at_5=1.0,
                    retrieval_recall_at_10=1.0,
                    xref_completeness=1.0,
                    citation_verified_rate=1.0,
                    latencies_json={"total_ms": 55.0},
                    details_json={"category": "subtle_violation"},
                )
            )

        settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
        store = InMemoryObjectStore()
        qdrant = AsyncQdrantClient(":memory:")
        app = create_app(
            settings,
            session_factory=db_session_factory,
            object_store=store,
            qdrant=qdrant,
            model_port=DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3),
            llm_port=DeterministicFallbackLlmAdapter(),
        )
        try:
            async with httpx.AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                runs_resp = await client.get("/api/v1/evals/runs")
                assert runs_resp.status_code == 200
                runs_body = runs_resp.json()
                assert len(runs_body["runs"]) == 2
                assert runs_body["runs"][0]["run_id"] == run_b_id
                assert runs_body["runs"][1]["run_id"] == run_a_id
                assert runs_resp.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER

                # Default diff (latest 2 runs when run_a / run_b omitted)
                diff_default = await client.get("/api/v1/evals/diff")
                assert diff_default.status_code == 200
                diff_body: dict[str, Any] = diff_default.json()
                assert diff_body["run_a_id"] == run_a_id
                assert diff_body["run_b_id"] == run_b_id
                assert diff_body["metadata"]["profile_changed"] is True
                assert diff_body["metadata"]["snapshot_changed"] is True
                assert diff_body["layer1_deltas"]["recall_at_5"] == pytest.approx(0.06)
                assert diff_body["gate_verdict"]["passed"] is True

                # Explicit query params
                diff_explicit = await client.get(
                    f"/api/v1/evals/diff?run_a={run_a_id}&run_b={run_b_id}"
                )
                assert diff_explicit.status_code == 200
                assert diff_explicit.json()["run_b_id"] == run_b_id

                # UI dashboard
                ui_evals = await client.get("/ui/evals")
                assert ui_evals.status_code == 200
                assert "eval-bge-v1" in ui_evals.text
                assert "eval-cohere-v2" in ui_evals.text
                assert "bge_m3" in ui_evals.text
                assert "cohere_v3" in ui_evals.text
                assert "case-01-gep45-drift" in ui_evals.text
                assert UPL_DISCLAIMER_TEXT in ui_evals.text
                assert ui_evals.headers["X-Compliance-Disclaimer"] == UPL_DISCLAIMER_HEADER
        finally:
            await qdrant.close()


class TestSovereignEntrypointWiring:
    async def test_worker_web_and_cli_enforce_enclave_model_service_and_otlp_guards(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        from compliance_copilot.api.app import create_app
        from compliance_copilot.cli import _resolve_retrieval_port as cli_resolve_retrieval_port
        from compliance_copilot.worker import ComplianceWorker

        bad_model_settings = Settings(
            _env_file=None,
            sovereign_mode=SovereignMode.ENCLAVE,
            model_service_url="https://us.external-bge.example.com",
        )
        store = InMemoryObjectStore()
        qdrant = AsyncQdrantClient(":memory:")
        try:
            # 1. CLI retrieval port wiring
            with pytest.raises(SovereigntyViolationError):
                cli_resolve_retrieval_port(bad_model_settings, RetrievalProfile.BGE_M3)

            # 2. Worker retrieval port wiring
            worker = ComplianceWorker(
                settings=bad_model_settings,
                session_factory=db_session_factory,
                object_store=store,
                qdrant=qdrant,
            )
            with pytest.raises(SovereigntyViolationError):
                worker._resolve_retrieval_port(RetrievalProfile.BGE_M3)

            # 3. FastAPI create_app lifespan wiring for model_service_url & otlp_endpoint
            app_bad_model = create_app(
                bad_model_settings,
                session_factory=db_session_factory,
                object_store=store,
                qdrant=qdrant,
                llm_port=DeterministicFallbackLlmAdapter(),
            )
            with pytest.raises(SovereigntyViolationError):
                async with app_bad_model.router.lifespan_context(app_bad_model):
                    pass

            bad_otlp_settings = Settings(
                _env_file=None,
                sovereign_mode=SovereignMode.ENCLAVE,
                otlp_endpoint="https://us.otlp.vendor.com/v1/traces",
            )
            app_bad_otlp = create_app(
                bad_otlp_settings,
                session_factory=db_session_factory,
                object_store=store,
                qdrant=qdrant,
                model_port=DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3),
                llm_port=DeterministicFallbackLlmAdapter(),
            )
            with pytest.raises(SovereigntyViolationError):
                async with app_bad_otlp.router.lifespan_context(app_bad_otlp):
                    pass
        finally:
            await qdrant.close()
