"""Wave 1 Foundation Tests (TDD): config, domain, observability, ObjectStore, ORM, JobQueue."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.adapters.s3_object_store import InMemoryObjectStore, S3ObjectStore
from compliance_copilot.config import (
    UPL_DISCLAIMER_TEXT,
    Settings,
    SovereigntyViolationError,
)
from compliance_copilot.db.jobs import ClaimedJob, PostgresJobQueue
from compliance_copilot.db.models import (
    AuditFindingRow,
    AuditReportRow,
    AuditSessionRow,
    Base,
    CitationEdgeRow,
    CorpusSnapshotRow,
    EvalCaseResultRow,
    EvalRunRow,
    JobRow,
    ParentSectionRow,
    QaTurnRow,
    RegulatoryDocumentRow,
    SessionDocumentRow,
)
from compliance_copilot.domain.models import (
    AuditReport,
    Authority,
    CitationSpan,
    DocumentRole,
    JobStatus,
    JobType,
    RetrievalProfile,
    RuleFinding,
    SovereignMode,
    StageLatenciesMs,
    VerdictStatus,
)
from compliance_copilot.observability import configure_logging, init_tracing
from compliance_copilot.ports.object_store import ObjectNotFoundError, ObjectStore


class TestConfigAndSovereignty:
    def test_settings_validate_without_env_vars(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.sovereign_mode == SovereignMode.ENCLAVE
        assert settings.default_retrieval_profile == RetrievalProfile.BGE_M3
        assert settings.collection_for_profile(RetrievalProfile.BGE_M3) == "compliance_bge_m3"
        assert settings.collection_for_profile(RetrievalProfile.COHERE_V3) == "compliance_cohere_v3"
        assert "not legal advice" in UPL_DISCLAIMER_TEXT.lower()

    def test_enforce_sovereign_env_sets_offline_vars(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_vars = (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "DO_NOT_TRACK",
        )
        for var in env_vars:
            monkeypatch.delenv(var, raising=False)

        settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
        settings.enforce_sovereign_env()

        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        assert os.environ["HF_DATASETS_OFFLINE"] == "1"
        assert os.environ["DO_NOT_TRACK"] == "1"

    def test_enclave_mode_rejects_cohere_and_cross_region_endpoints(self) -> None:
        enclave = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)

        with pytest.raises(SovereigntyViolationError):
            enclave.assert_external_saas_allowed("cohere_api")

        with pytest.raises(SovereigntyViolationError):
            enclave.assert_external_saas_allowed("vllm", endpoint="https://us.example.com/v1")

        with pytest.raises(SovereigntyViolationError):
            enclave.assert_external_saas_allowed("vllm", endpoint="https://global.example.com/v1")

    def test_dev_hybrid_allows_safe_endpoints_but_blocks_us_global_prefixes(self) -> None:
        hybrid = Settings(_env_file=None, sovereign_mode=SovereignMode.DEV_HYBRID)
        hybrid.assert_external_saas_allowed("cohere_api", endpoint="https://api.cohere.com/v2")

        with pytest.raises(SovereigntyViolationError):
            hybrid.assert_external_saas_allowed(
                "bedrock", endpoint="https://us.bedrock.amazonaws.com"
            )

        with pytest.raises(SovereigntyViolationError):
            hybrid.assert_external_saas_allowed(
                "inference", endpoint="https://global.inference.example.com"
            )


class TestDomainModelsAndObservability:
    def test_domain_enums_and_audit_report_contract(self) -> None:
        assert RetrievalProfile.BGE_M3.collection_name == "compliance_bge_m3"
        assert RetrievalProfile.COHERE_V3.collection_name == "compliance_cohere_v3"
        assert set(VerdictStatus) == {
            VerdictStatus.PASS,
            VerdictStatus.FAIL,
            VerdictStatus.INSUFFICIENT_EVIDENCE,
            VerdictStatus.REQUIRES_EXPERT_RULING,
        }
        assert JobStatus.LEASED.value == "leased"
        assert JobType.PACKET_AUDIT.value == "packet_audit"
        assert DocumentRole.CUSMA_CERTIFICATE.value == "cusma_certificate"

        span = CitationSpan(
            doc_id="CBSA-D13-4-7",
            authority=Authority.CBSA,
            section_id="D13-4-7-Sec-12",
            page_start=4,
            verbatim_quote="Royalties and licence fees required as a condition of sale.",
            verified=True,
        )
        finding = RuleFinding(
            finding_id="f-1",
            obligation_id="CBSA-VAL-ROYALTY",
            authority=Authority.CBSA,
            rule_title="Mandatory software royalty inclusion",
            verdict=VerdictStatus.FAIL,
            severity="critical",
            rationale="Contract mandates royalty omitted from CI1 declared value.",
            citations=[span],
            source="deterministic",
        )
        report = AuditReport(
            report_id="rep-1",
            session_id="sess-1",
            corpus_snapshot_id="snap-v1",
            playbook_version="v1",
            retrieval_profile=RetrievalProfile.BGE_M3,
            llm_model="c4ai-command-r-v01",
            overall_verdict=VerdictStatus.FAIL,
            findings=[finding],
            latencies=StageLatenciesMs(total_ms=42.5),
            disclaimer=UPL_DISCLAIMER_TEXT,
            created_at=datetime.now(UTC),
        )
        assert report.overall_verdict == VerdictStatus.FAIL
        assert report.findings[0].citations[0].verified is True

    def test_observability_configures_logging_and_tracing(self) -> None:
        configure_logging("INFO")
        tracer = init_tracing("compliance-copilot-test", otlp_endpoint=None)
        assert tracer is not None
        with tracer.start_as_current_span("test-span") as span:
            assert span is not None

    @pytest.mark.parametrize(
        "bad_otlp_endpoint",
        [
            "https://us.otlp.vendor.com/v1/traces",
            "https://otlp.ca-vendor.example.com/v1/traces",
            "http://remote-collector:4318/v1/traces",
        ],
    )
    def test_init_tracing_rejects_external_otlp_endpoints_in_enclave(
        self, bad_otlp_endpoint: str
    ) -> None:
        with pytest.raises(SovereigntyViolationError):
            init_tracing(
                "compliance-copilot-test",
                otlp_endpoint=bad_otlp_endpoint,
                sovereign_mode=SovereignMode.ENCLAVE,
            )

        # Local OTLP endpoint remains allowed in enclave
        local_tracer = init_tracing(
            "compliance-copilot-test",
            otlp_endpoint="http://localhost:4318/v1/traces",
            sovereign_mode=SovereignMode.ENCLAVE,
        )
        assert local_tracer is not None


class TestObjectStore:
    async def test_in_memory_object_store_crud_and_health(self) -> None:
        store = InMemoryObjectStore()
        assert isinstance(store, ObjectStore)
        assert await store.healthcheck() is True

        key_a = "sessions/s1/contract.pdf"
        key_b = "sessions/s1/invoice.pdf"
        key_other = "sessions/s2/other.pdf"

        await store.put_bytes(key_a, b"contract-bytes", content_type="application/pdf")
        await store.put_bytes(key_b, b"invoice-bytes", content_type="application/pdf")
        await store.put_bytes(key_other, b"other-bytes")

        assert await store.exists(key_a) is True
        assert await store.exists("sessions/s1/missing.pdf") is False
        assert await store.get_bytes(key_a) == b"contract-bytes"

        listed = await store.list_prefix("sessions/s1/")
        assert sorted(listed) == [key_a, key_b]

        deleted = await store.delete_prefix("sessions/s1/")
        assert deleted == 2
        assert await store.exists(key_a) is False
        assert await store.exists(key_other) is True

        with pytest.raises(ObjectNotFoundError):
            await store.get_bytes(key_a)

    async def test_s3_object_store_unit_operations_with_mock_client(self) -> None:
        mock_client = MagicMock()
        objects: dict[str, bytes] = {}

        def head_bucket(Bucket: str) -> dict[str, Any]:
            return {"Bucket": Bucket}

        def put_object(Bucket: str, Key: str, Body: bytes, ContentType: str) -> dict[str, Any]:
            objects[Key] = Body
            return {"ETag": "mock-etag"}

        def get_object(Bucket: str, Key: str) -> dict[str, Any]:
            if Key not in objects:
                raise ClientError(
                    {"Error": {"Code": "NoSuchKey", "Message": "Not found"}}, "GetObject"
                )
            body = MagicMock()
            body.read.return_value = objects[Key]
            return {"Body": body}

        def head_object(Bucket: str, Key: str) -> dict[str, Any]:
            if Key not in objects:
                raise ClientError(
                    {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject"
                )
            return {"ContentLength": len(objects[Key])}

        def list_objects_v2(
            Bucket: str, Prefix: str, ContinuationToken: str | None = None
        ) -> dict[str, Any]:
            keys = [{"Key": k} for k in sorted(objects) if k.startswith(Prefix)]
            return {"Contents": keys, "IsTruncated": False}

        def delete_objects(Bucket: str, Delete: dict[str, Any]) -> dict[str, Any]:
            deleted = []
            for item in Delete["Objects"]:
                k = item["Key"]
                if k in objects:
                    del objects[k]
                    deleted.append({"Key": k})
            return {"Deleted": deleted}

        mock_client.head_bucket.side_effect = head_bucket
        mock_client.put_object.side_effect = put_object
        mock_client.get_object.side_effect = get_object
        mock_client.head_object.side_effect = head_object
        mock_client.list_objects_v2.side_effect = list_objects_v2
        mock_client.delete_objects.side_effect = delete_objects

        store = S3ObjectStore(
            endpoint_url="http://localhost:9000",
            access_key="minioadmin",
            secret_key="minioadmin",
            bucket="compliance-copilot",
            client=mock_client,
        )
        assert isinstance(store, ObjectStore)
        assert await store.healthcheck() is True

        await store.put_bytes("sessions/s1/doc.txt", b"hello", content_type="text/plain")
        assert await store.exists("sessions/s1/doc.txt") is True
        assert await store.get_bytes("sessions/s1/doc.txt") == b"hello"
        assert await store.list_prefix("sessions/s1/") == ["sessions/s1/doc.txt"]
        assert await store.delete_prefix("sessions/s1/") == 1
        assert await store.exists("sessions/s1/doc.txt") is False

        with pytest.raises(ObjectNotFoundError):
            await store.get_bytes("sessions/s1/doc.txt")

    async def test_s3_object_store_handles_bucket_already_owned_by_you(self) -> None:
        mock_client = MagicMock()
        objects: dict[str, bytes] = {}

        def head_bucket(Bucket: str) -> dict[str, Any]:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket")

        def create_bucket(**_kwargs: Any) -> dict[str, Any]:
            raise ClientError(
                {"Error": {"Code": "BucketAlreadyOwnedByYou", "Message": "Owned"}},
                "CreateBucket",
            )

        def put_object(Bucket: str, Key: str, Body: bytes, ContentType: str) -> dict[str, Any]:
            objects[Key] = Body
            return {"ETag": "mock-etag"}

        mock_client.head_bucket.side_effect = head_bucket
        mock_client.create_bucket.side_effect = create_bucket
        mock_client.put_object.side_effect = put_object

        store = S3ObjectStore(
            endpoint_url="http://localhost:9000",
            access_key="minioadmin",
            secret_key="minioadmin",
            bucket="compliance-copilot",
            client=mock_client,
        )
        key = await store.put_bytes("sessions/s-race/doc.txt", b"race-safe")
        assert key == "sessions/s-race/doc.txt"
        assert objects["sessions/s-race/doc.txt"] == b"race-safe"
        mock_client.create_bucket.assert_called_once()


class TestDatabaseSchemaAndCascades:
    def test_all_12_tables_registered_in_metadata(self) -> None:
        expected_tables = {
            "corpus_snapshots",
            "regulatory_documents",
            "parent_sections",
            "citation_edges",
            "audit_sessions",
            "session_documents",
            "jobs",
            "audit_reports",
            "audit_findings",
            "qa_turns",
            "eval_runs",
            "eval_case_results",
        }
        assert expected_tables == set(Base.metadata.tables.keys())

    async def test_session_and_corpus_and_eval_cascade_deletes(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        now = datetime.now(UTC)

        async with db_session_factory() as session:
            snapshot = CorpusSnapshotRow(
                id="snap-v1",
                snapshot_label="v1",
                snapshot_hash="hash-1",
                retrieval_profile="bge_m3",
                document_count=1,
                chunk_count=2,
                is_active=True,
                created_at=now,
            )
            reg_doc = RegulatoryDocumentRow(
                id="reg-1",
                corpus_snapshot_id="snap-v1",
                doc_id="D13-4-7",
                authority="CBSA",
                title="Valuation Royalties",
                source_url="https://example.ca/d13-4-7",
                raw_object_key="corpus/snap-v1/D13-4-7/doc.md",
                sha256="abc123",
                version_tag="v1",
                created_at=now,
            )
            parent = ParentSectionRow(
                id="p-1",
                corpus_snapshot_id="snap-v1",
                regulatory_document_id="reg-1",
                doc_id="D13-4-7",
                authority="CBSA",
                section_id="D13-4-7-Sec-12",
                heading_path=["D13-4-7", "Royalties"],
                page_start=1,
                page_end=2,
                markdown_text="Royalties must be added to price paid or payable.",
            )
            edge = CitationEdgeRow(
                corpus_snapshot_id="snap-v1",
                source_doc_id="D13-4-7",
                source_section_id="D13-4-7-Sec-12",
                target_ref="D13-11-6",
                target_doc_id="D13-11-6",
                target_section_id="D13-11-6",
                edge_type="cross_reference",
            )

            audit_sess = AuditSessionRow(
                id="sess-1",
                title="Deal Packet 1",
                status="completed",
                corpus_snapshot_id="snap-v1",
                retrieval_profile="bge_m3",
                transaction_profile_json={"direction": "import", "product_kind": "hybrid"},
                created_at=now,
                updated_at=now,
            )
            sess_doc = SessionDocumentRow(
                id="sdoc-1",
                session_id="sess-1",
                filename="invoice.pdf",
                document_role="commercial_invoice",
                content_type="application/pdf",
                object_key="sessions/sess-1/invoice.pdf",
                sha256="def456",
                size_bytes=1024,
                parsed_markdown="# Invoice",
                created_at=now,
            )
            report = AuditReportRow(
                id="rep-1",
                session_id="sess-1",
                job_id="job-1",
                corpus_snapshot_id="snap-v1",
                playbook_version="v1",
                retrieval_profile="bge_m3",
                llm_model="c4ai-command-r-v01",
                overall_verdict="FAIL",
                latencies_json={"total_ms": 100.0},
                extracted_packet_json={"session_id": "sess-1"},
                disclaimer=UPL_DISCLAIMER_TEXT,
                created_at=now,
            )
            finding = AuditFindingRow(
                id="find-1",
                report_id="rep-1",
                session_id="sess-1",
                obligation_id="CBSA-VAL-ROYALTY",
                authority="CBSA",
                rule_title="Royalty Inclusion",
                verdict="FAIL",
                severity="critical",
                rationale="Omitted royalty.",
                remediation="Add royalty to declared value.",
                citations_json=[],
                evidence_facts_json={"royalty_cad": 5000.0},
                source="deterministic",
            )
            qa_turn = QaTurnRow(
                id="qa-1",
                session_id="sess-1",
                question="Why did this fail?",
                answer="Because royalty was omitted.",
                citations_json=[],
                tool_steps_json=[],
                retrieval_profile="bge_m3",
                llm_model="c4ai-command-r-v01",
                created_at=now,
            )
            eval_run = EvalRunRow(
                id="eval-1",
                suite_name="golden_suite_v1",
                git_sha="deadbeef",
                dirty_worktree=False,
                corpus_snapshot_id="snap-v1",
                corpus_snapshot_hash="hash-1",
                playbook_version="v1",
                retrieval_profile="bge_m3",
                llm_model="c4ai-command-r-v01",
                layer1_metrics_json={"recall_at_5": 0.9},
                layer2_metrics_json={"false_clearance_rate": 0.0},
                stage_latencies_summary_json={"total_ms": {"p50": 50.0}},
                created_at=now,
            )
            eval_case = EvalCaseResultRow(
                id="ec-1",
                eval_run_id="eval-1",
                case_id="case-01",
                language="en",
                predicted_verdict="FAIL",
                expected_verdict="FAIL",
                false_clearance=False,
                retrieval_recall_at_5=1.0,
                retrieval_recall_at_10=1.0,
                xref_completeness=1.0,
                citation_verified_rate=1.0,
                latencies_json={"total_ms": 20.0},
                details_json={},
            )

            session.add_all(
                [
                    snapshot,
                    reg_doc,
                    parent,
                    edge,
                    audit_sess,
                    sess_doc,
                    report,
                    finding,
                    qa_turn,
                    eval_run,
                    eval_case,
                ]
            )
            await session.commit()

        # Verify TZDateTime readback preserves UTC tzinfo and delete cascades work
        async with db_session_factory() as session:
            loaded_sess = await session.get(AuditSessionRow, "sess-1")
            assert loaded_sess is not None
            assert loaded_sess.created_at.tzinfo is not None
            await session.delete(loaded_sess)

            loaded_snap = await session.get(CorpusSnapshotRow, "snap-v1")
            assert loaded_snap is not None
            await session.delete(loaded_snap)

            loaded_eval = await session.get(EvalRunRow, "eval-1")
            assert loaded_eval is not None
            await session.delete(loaded_eval)
            await session.commit()

        async with db_session_factory() as session:
            assert (await session.scalars(select(SessionDocumentRow))).all() == []
            assert (await session.scalars(select(AuditReportRow))).all() == []
            assert (await session.scalars(select(AuditFindingRow))).all() == []
            assert (await session.scalars(select(QaTurnRow))).all() == []
            assert (await session.scalars(select(RegulatoryDocumentRow))).all() == []
            assert (await session.scalars(select(ParentSectionRow))).all() == []
            assert (await session.scalars(select(CitationEdgeRow))).all() == []
            assert (await session.scalars(select(EvalCaseResultRow))).all() == []


class TestPostgresJobQueue:
    async def test_enqueue_idempotency_claim_reclaim_complete_fail(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        queue = PostgresJobQueue(db_session_factory)

        job_id_1 = await queue.enqueue(
            JobType.PACKET_AUDIT,
            {"session_id": "sess-1"},
            idempotency_key="audit:sess-1:snap-v1",
        )
        job_id_2 = await queue.enqueue(
            JobType.PACKET_AUDIT,
            {"session_id": "sess-1"},
            idempotency_key="audit:sess-1:snap-v1",
        )
        assert job_id_1 == job_id_2

        # Claim with expired lease (-1s) to simulate preempted worker
        claimed_1 = await queue.claim_next("worker-a", lease_seconds=-1)
        assert isinstance(claimed_1, ClaimedJob)
        assert claimed_1.id == job_id_1
        assert claimed_1.attempts == 1
        assert claimed_1.worker_id == "worker-a"

        # Expired lease is immediately reclaimable by worker-b with attempts == 2
        reclaimed = await queue.claim_next("worker-b", lease_seconds=120)
        assert reclaimed is not None
        assert reclaimed.id == job_id_1
        assert reclaimed.attempts == 2
        assert reclaimed.worker_id == "worker-b"

        # Active lease cannot be claimed by another worker
        assert await queue.claim_next("worker-c", lease_seconds=120) is None

        # Complete marks status=completed and records result
        await queue.complete(job_id_1, result={"report_id": "rep-1"})
        assert await queue.claim_next("worker-c", lease_seconds=120) is None

        async with db_session_factory() as session:
            row = await session.get(JobRow, job_id_1)
            assert row is not None
            assert row.status == JobStatus.COMPLETED.value
            assert row.result == {"report_id": "rep-1"}

        # Fail marks status=failed and records error_message; max_attempts guards retry
        job_fail_id = await queue.enqueue(
            JobType.CORPUS_INGEST,
            {"snapshot_id": "snap-v2"},
            idempotency_key="ingest:snap-v2",
            max_attempts=1,
        )
        claimed_fail = await queue.claim_next("worker-a", lease_seconds=-1)
        assert claimed_fail is not None
        assert claimed_fail.id == job_fail_id
        assert claimed_fail.attempts == 1
        # attempts == max_attempts (1), so expired lease will NOT be reclaimed
        assert await queue.claim_next("worker-b", lease_seconds=60) is None

        await queue.fail(job_fail_id, "simulated crash")
        async with db_session_factory() as session:
            fail_row = await session.get(JobRow, job_fail_id)
            assert fail_row is not None
            assert fail_row.status == JobStatus.FAILED.value
            assert fail_row.error_message == "simulated crash"

    async def test_stale_lease_fencing_blocks_stale_complete_and_fail(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        queue = PostgresJobQueue(db_session_factory)
        job_id = await queue.enqueue(
            JobType.PACKET_AUDIT,
            {"session_id": "sess-fence"},
            idempotency_key="audit:sess-fence:snap-v1",
        )

        # worker-1 claims with expired lease, then worker-2 reclaims (attempts=2) and completes
        claim_1 = await queue.claim_next("worker-1", lease_seconds=-1)
        assert claim_1 is not None
        assert claim_1.attempts == 1

        claim_2 = await queue.claim_next("worker-2", lease_seconds=120)
        assert claim_2 is not None
        assert claim_2.attempts == 2

        # Stale worker-1 cannot complete after worker-2 reclaimed
        stale_complete = await queue.complete(
            job_id,
            result={"report_id": "stale-rep"},
            worker_id="worker-1",
            expected_attempts=1,
        )
        assert stale_complete is False

        # Active worker-2 completes successfully
        ok_complete = await queue.complete(
            job_id,
            result={"report_id": "winner-rep"},
            worker_id="worker-2",
            expected_attempts=2,
        )
        assert ok_complete is True

        # Stale worker-1 cannot overwrite completed job with fail()
        stale_fail = await queue.fail(
            job_id,
            "stale worker crash",
            worker_id="worker-1",
            expected_attempts=1,
        )
        assert stale_fail is False

        async with db_session_factory() as session:
            row = await session.get(JobRow, job_id)
            assert row is not None
            assert row.status == JobStatus.COMPLETED.value
            assert row.worker_id == "worker-2"
            assert row.attempts == 2
            assert row.result == {"report_id": "winner-rep"}
            assert row.error_message is None
