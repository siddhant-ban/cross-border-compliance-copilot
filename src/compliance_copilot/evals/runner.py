"""3-layer Sovereign EvalRunner, Postgres Eval Ledger persistence, and run diffing."""

from __future__ import annotations

import json
import math
import subprocess
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.audit.auditor import PacketAuditor
from compliance_copilot.audit.extractor import PacketExtractor
from compliance_copilot.audit.playbooks import PlaybookRegistry
from compliance_copilot.audit.schemas import (
    DriftManifest,
    GoldenPacketCase,
    GoldenSuiteManifest,
    PlaybookObligation,
    QaCalibrationItem,
)
from compliance_copilot.audit.session_manager import SessionManager
from compliance_copilot.config import Settings
from compliance_copilot.db.models import (
    CorpusSnapshotRow,
    EvalCaseResultRow,
    EvalRunRow,
)
from compliance_copilot.domain.models import (
    AuditReport,
    DocumentRole,
    RetrievalProfile,
    StageLatenciesMs,
    VerdictStatus,
)
from compliance_copilot.evals.layer1_retrieval import (
    Layer1Metrics,
    RetrievalCaseEval,
    score_retrieval_layer,
    score_single_retrieval_case,
)
from compliance_copilot.evals.layer2_decisions import (
    CasePrediction,
    Layer2Metrics,
    score_decision_layer,
)
from compliance_copilot.evals.layer3_qa_judge import (
    Layer3Metrics,
    calibrate_judge,
)
from compliance_copilot.ingestion.chunker import HierarchicalChunker
from compliance_copilot.ingestion.corpus_fetcher import CorpusFetcher
from compliance_copilot.ingestion.indexer import CorpusIndexer
from compliance_copilot.ingestion.parser import DoclingParser
from compliance_copilot.ports.llm import LlmPort
from compliance_copilot.ports.object_store import ObjectStore
from compliance_copilot.ports.retrieval_models import EmbeddingRerankPort
from compliance_copilot.retrieval.retriever import HybridRetriever, RetrievedClause

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
_NON_PASS_VERDICTS = frozenset(
    {
        VerdictStatus.FAIL,
        VerdictStatus.INSUFFICIENT_EVIDENCE,
        VerdictStatus.REQUIRES_EXPERT_RULING,
    }
)


class StageLatencySummary(BaseModel):
    """p50 / p95 / mean latency summary (ms) for a single pipeline stage."""

    p50_ms: float
    p95_ms: float
    mean_ms: float = 0.0


class EvalRunRecord(BaseModel):
    """Canonical evaluation run record persisted in PostgreSQL eval_runs ledger."""

    run_id: str
    suite_name: str
    git_sha: str
    dirty_worktree: bool
    corpus_snapshot_id: str
    corpus_snapshot_hash: str
    playbook_version: str
    retrieval_profile: RetrievalProfile
    llm_model: str
    layer1: Layer1Metrics
    layer2: Layer2Metrics
    layer3: Layer3Metrics | None = None
    drift_flip_accuracy: float | None = None
    stage_latencies_summary: dict[str, dict[str, float]] = Field(default_factory=dict)
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    created_at: datetime

    @field_validator("stage_latencies_summary", mode="before")
    @classmethod
    def _coerce_latency_summary(
        cls, value: Any
    ) -> dict[str, dict[str, float]]:
        if not isinstance(value, dict):
            return {}
        out: dict[str, dict[str, float]] = {}
        for k, v in value.items():
            if isinstance(v, StageLatencySummary):
                out[str(k)] = {
                    "p50_ms": float(v.p50_ms),
                    "p95_ms": float(v.p95_ms),
                    "mean_ms": float(v.mean_ms),
                }
            elif isinstance(v, dict):
                out[str(k)] = {str(sk): float(sv) for sk, sv in v.items()}
        return out


def infer_document_role(filename: str) -> DocumentRole:
    """Infer DocumentRole from English or French deal-packet filenames."""
    low = filename.lower()
    if "contract" in low or "contrat" in low:
        return DocumentRole.CONTRACT
    if "invoice" in low or "facture" in low:
        return DocumentRole.COMMERCIAL_INVOICE
    if "cusma" in low or "aceum" in low:
        return DocumentRole.CUSMA_CERTIFICATE
    if "tech_spec" in low or "fiche_technique" in low or "tech" in low:
        return DocumentRole.TECH_SPEC
    if "bom" in low or "nomenclature" in low:
        return DocumentRole.BOM_SUMMARY
    return DocumentRole.OTHER


def _get_git_metadata(repo_root: Path) -> tuple[str, bool]:
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        git_sha = sha_proc.stdout.strip() if sha_proc.returncode == 0 else "unknown"
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else False
        return (git_sha or "unknown"), dirty
    except Exception:
        return "unknown", False


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    idx = pct * (n - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    frac = idx - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def summarize_stage_latencies(
    latencies: Sequence[StageLatenciesMs],
) -> dict[str, dict[str, float]]:
    """Compute p50, p95, and mean latencies across all stage metrics."""
    stages = (
        "parse_ms",
        "extract_ms",
        "retrieve_ms",
        "rerank_ms",
        "generate_ms",
        "verify_ms",
        "total_ms",
    )
    summary: dict[str, dict[str, float]] = {}
    for stage in stages:
        vals = sorted(float(getattr(lat, stage)) for lat in latencies)
        mean_val = sum(vals) / len(vals) if vals else 0.0
        stage_summary = StageLatencySummary(
            p50_ms=_percentile(vals, 0.50),
            p95_ms=_percentile(vals, 0.95),
            mean_ms=mean_val,
        )
        summary[stage] = stage_summary.model_dump()
    return summary


def _build_case_retrieval_query(
    case: GoldenPacketCase,
    obligations: Sequence[PlaybookObligation],
) -> str:
    parts: list[str] = [
        case.title,
        f"{case.transaction.direction} {case.transaction.product_kind} "
        f"{case.transaction.origin_country} to {case.transaction.destination_country}",
    ]
    for ob in obligations:
        parts.append(ob.query_hint)
    if case.transaction.product_kind in {"software", "hybrid"}:
        parts.append("CUSMA Chapter 19 electronic signatures digital trade")
    if case.transaction.direction == "export":
        parts.append("CBSA D20-1-1 D19-10-2 export reporting declaration")
    if case.transaction.cusma_claimed:
        parts.append("CBSA D11-4-2 CUSMA Annex 5-A Chapter 4 Annex 4-B")
    return " ".join(parts)


def _merge_clauses(
    primary_list: Sequence[RetrievedClause],
    extra_lists: Sequence[Sequence[RetrievedClause]],
) -> list[RetrievedClause]:
    seen: set[tuple[str, str]] = set()
    merged: list[RetrievedClause] = []
    for clause in primary_list:
        key = (clause.doc_id, clause.section_id)
        if key not in seen:
            seen.add(key)
            merged.append(clause)
    for lst in extra_lists:
        for clause in lst:
            key = (clause.doc_id, clause.section_id)
            if key not in seen:
                seen.add(key)
                merged.append(clause)
    return merged


def _eval_row_to_record(row: EvalRunRow) -> EvalRunRecord:
    return EvalRunRecord(
        run_id=row.id,
        suite_name=row.suite_name,
        git_sha=row.git_sha,
        dirty_worktree=row.dirty_worktree,
        corpus_snapshot_id=row.corpus_snapshot_id,
        corpus_snapshot_hash=row.corpus_snapshot_hash,
        playbook_version=row.playbook_version,
        retrieval_profile=RetrievalProfile(row.retrieval_profile),
        llm_model=row.llm_model,
        layer1=Layer1Metrics.model_validate(row.layer1_metrics_json),
        layer2=Layer2Metrics.model_validate(row.layer2_metrics_json),
        layer3=(
            Layer3Metrics.model_validate(row.layer3_metrics_json)
            if row.layer3_metrics_json is not None
            else None
        ),
        drift_flip_accuracy=row.drift_flip_accuracy,
        stage_latencies_summary=dict(row.stage_latencies_summary_json),
        total_tokens=row.total_tokens,
        estimated_cost_usd=row.estimated_cost_usd,
        created_at=row.created_at,
    )


async def load_eval_run(
    session_factory: async_sessionmaker[AsyncSession],
    run_id: str,
) -> EvalRunRecord | None:
    """Load a single EvalRunRecord by ID from PostgreSQL."""
    async with session_factory() as session:
        row = await session.get(EvalRunRow, run_id)
        if row is None:
            return None
        return _eval_row_to_record(row)


async def list_eval_runs(
    session_factory: async_sessionmaker[AsyncSession],
    limit: int = 20,
) -> list[EvalRunRecord]:
    """List EvalRunRecords ordered newest-first from PostgreSQL."""
    async with session_factory() as session:
        rows = (
            await session.scalars(
                select(EvalRunRow)
                .order_by(EvalRunRow.created_at.desc(), EvalRunRow.id.desc())
                .limit(limit)
            )
        ).all()
        return [_eval_row_to_record(r) for r in rows]


def compute_run_diff(run_a: EvalRunRecord, run_b: EvalRunRecord) -> dict[str, Any]:
    """Compute structured metric deltas (run_b - run_a) between two EvalRunRecords."""
    l1_deltas = {
        "recall_at_5": run_b.layer1.recall_at_5 - run_a.layer1.recall_at_5,
        "recall_at_10": run_b.layer1.recall_at_10 - run_a.layer1.recall_at_10,
        "ndcg_at_10": run_b.layer1.ndcg_at_10 - run_a.layer1.ndcg_at_10,
        "xref_completeness": run_b.layer1.xref_completeness - run_a.layer1.xref_completeness,
        "fr_en_recall_delta": run_b.layer1.fr_en_recall_delta - run_a.layer1.fr_en_recall_delta,
    }
    l2_deltas = {
        "false_clearance_rate": (
            run_b.layer2.false_clearance_rate - run_a.layer2.false_clearance_rate
        ),
        "critical_violation_recall": (
            run_b.layer2.critical_violation_recall - run_a.layer2.critical_violation_recall
        ),
        "omission_recall": run_b.layer2.omission_recall - run_a.layer2.omission_recall,
        "verdict_macro_f1": run_b.layer2.verdict_macro_f1 - run_a.layer2.verdict_macro_f1,
        "abstention_f1": run_b.layer2.abstention_f1 - run_a.layer2.abstention_f1,
        "citation_verification_rate": (
            run_b.layer2.citation_verification_rate - run_a.layer2.citation_verification_rate
        ),
    }

    l3_deltas: dict[str, float] | None = None
    if run_a.layer3 is not None and run_b.layer3 is not None:
        l3_deltas = {
            "groundedness_rate": run_b.layer3.groundedness_rate - run_a.layer3.groundedness_rate,
            "completeness_rate": run_b.layer3.completeness_rate - run_a.layer3.completeness_rate,
            "actionability_rate": run_b.layer3.actionability_rate - run_a.layer3.actionability_rate,
            "judge_calibration_kappa": (
                run_b.layer3.judge_calibration_kappa - run_a.layer3.judge_calibration_kappa
            ),
        }

    drift_delta: float | None = None
    if run_a.drift_flip_accuracy is not None and run_b.drift_flip_accuracy is not None:
        drift_delta = run_b.drift_flip_accuracy - run_a.drift_flip_accuracy

    p95_a = run_a.stage_latencies_summary.get("total_ms", {}).get("p95_ms")
    p95_b = run_b.stage_latencies_summary.get("total_ms", {}).get("p95_ms")
    p95_delta = (p95_b - p95_a) if (p95_a is not None and p95_b is not None) else None

    return {
        "run_a_id": run_a.run_id,
        "run_b_id": run_b.run_id,
        "metadata": {
            "snapshot_a": run_a.corpus_snapshot_id,
            "snapshot_b": run_b.corpus_snapshot_id,
            "snapshot_changed": run_a.corpus_snapshot_hash != run_b.corpus_snapshot_hash,
            "profile_a": run_a.retrieval_profile.value,
            "profile_b": run_b.retrieval_profile.value,
            "profile_changed": run_a.retrieval_profile != run_b.retrieval_profile,
            "llm_model_a": run_a.llm_model,
            "llm_model_b": run_b.llm_model,
            "model_changed": run_a.llm_model != run_b.llm_model,
        },
        "layer1_deltas": l1_deltas,
        "layer2_deltas": l2_deltas,
        "layer3_deltas": l3_deltas,
        "drift_flip_accuracy_delta": drift_delta,
        "latency_p95_total_ms_delta": p95_delta,
    }


class EvalRunner:
    """Orchestrates 3-layer eval execution, drift checks, and Postgres ledger persistence."""

    def __init__(
        self,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        qdrant: AsyncQdrantClient,
        object_store: ObjectStore,
        retrieval_port: EmbeddingRerankPort,
        llm_port: LlmPort,
        repo_root: Path | None = None,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._qdrant = qdrant
        self._object_store = object_store
        self._retrieval_port = retrieval_port
        self._llm_port = llm_port
        self._repo_root = repo_root or _DEFAULT_REPO_ROOT
        self._retriever = HybridRetriever(
            qdrant=qdrant,
            model_port=retrieval_port,
            session_factory=session_factory,
        )
        self._session_manager = SessionManager(
            session_factory=session_factory,
            object_store=object_store,
        )
        self._playbook_registry = PlaybookRegistry(version=settings.playbook_version)
        self._extractor = PacketExtractor()
        self._auditor = PacketAuditor(
            session_factory=session_factory,
            object_store=object_store,
            retriever=self._retriever,
            llm_port=llm_port,
            extractor=self._extractor,
            playbook_registry=self._playbook_registry,
            playbook_version=settings.playbook_version,
        )

    async def _ensure_snapshot(
        self,
        snapshot_id: str,
        corpus_manifest_path: Path,
        patch_markdown: tuple[str, str, str] | None = None,
    ) -> str:
        """Ensure corpus_snapshot_id exists in Postgres and Qdrant; return snapshot_hash."""
        async with self._session_factory() as session:
            existing_row = await session.get(CorpusSnapshotRow, snapshot_id)

        col_name = self._retrieval_port.collection_name
        has_qdrant_points = False
        if await self._qdrant.collection_exists(col_name):
            cnt = await self._qdrant.count(
                collection_name=col_name,
                count_filter=Filter(
                    must=[
                        FieldCondition(
                            key="corpus_snapshot_id",
                            match=MatchValue(value=snapshot_id),
                        )
                    ]
                ),
                exact=True,
            )
            has_qdrant_points = cnt.count > 0

        if existing_row is not None and has_qdrant_points:
            return existing_row.snapshot_hash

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
            manifest_path=corpus_manifest_path,
        )
        summary = await indexer.ingest_snapshot(
            snapshot_label=snapshot_id,
            profiles=[self._retrieval_port],
            snapshot_id=snapshot_id,
            patch_markdown=patch_markdown,
        )
        return summary.snapshot_hash

    async def _audit_golden_case_isolated(
        self,
        case: GoldenPacketCase,
        snapshot_id: str,
    ) -> tuple[AuditReport, list[RetrievedClause]]:
        """Run PacketAuditor and case-level retrieval in a temporary session, then purge."""
        temp_session_id = f"eval-tmp-{uuid.uuid4().hex[:16]}"
        await self._session_manager.create_session(
            transaction=case.transaction,
            title=f"[eval] {case.case_id}",
            retrieval_profile=self._retrieval_port.profile,
            corpus_snapshot_id=snapshot_id,
            session_id=temp_session_id,
        )
        try:
            packet_dir = self._repo_root / case.packet_dir
            docs_for_extract: list[tuple[DocumentRole, str]] = []
            for fname in case.document_files:
                fpath = packet_dir / fname
                raw_bytes = fpath.read_bytes()
                role = infer_document_role(fname)
                text = raw_bytes.decode("utf-8", errors="replace")
                docs_for_extract.append((role, text))
                await self._session_manager.upload_document(
                    session_id=temp_session_id,
                    filename=fname,
                    raw_bytes=raw_bytes,
                    document_role=role,
                    content_type="text/markdown; charset=utf-8",
                    parsed_markdown=text,
                )

            report = await self._auditor.run_audit(
                session_id=temp_session_id,
                corpus_snapshot_id=snapshot_id,
                profile=self._retrieval_port.profile,
            )

            packet = self._extractor.extract(
                session_id=temp_session_id,
                documents=docs_for_extract,
                tx=case.transaction,
            )
            obligations = self._playbook_registry.select_checks(packet)
            case_query = _build_case_retrieval_query(case, obligations)
            case_bundle = await self._retriever.retrieve(
                query=case_query,
                corpus_snapshot_id=snapshot_id,
                top_k=10,
            )
            extra_bundles: list[Sequence[RetrievedClause]] = []
            for ob in obligations:
                ob_bundle = await self._retriever.retrieve(
                    query=ob.query_hint,
                    corpus_snapshot_id=snapshot_id,
                    top_k=6,
                    authority_filter=[ob.authority],
                )
                extra_bundles.append(ob_bundle.clauses)

            merged_clauses = _merge_clauses(case_bundle.clauses, extra_bundles)
            return report, merged_clauses
        finally:
            await self._session_manager.delete_session(temp_session_id)

    async def run_suite(
        self,
        corpus_snapshot_id: str = "snap-v1",
        include_drift: bool = False,
        suite_manifest_path: Path | None = None,
        drift_manifest_path: Path | None = None,
        drift_patch_path: Path | None = None,
        calibration_slice_path: Path | None = None,
        corpus_manifest_path: Path | None = None,
    ) -> EvalRunRecord:
        """Execute all 16 golden packets, optional v1->v2 drift suite, and Layer 3 judge."""
        evals_root = self._repo_root / "data" / "evals"
        resolved_suite = suite_manifest_path or (evals_root / "manifests" / "golden_suite_v1.json")
        resolved_drift_manifest = drift_manifest_path or (
            evals_root / "manifests" / "drift_expectations_v1_to_v2.json"
        )
        resolved_drift_patch = drift_patch_path or (
            evals_root / "drift" / "gep45_amendment_v2_patch.md"
        )
        resolved_calibration = calibration_slice_path or (
            evals_root / "judge_calibration_slice.jsonl"
        )
        resolved_corpus_manifest = corpus_manifest_path or (
            self._repo_root / "data" / "corpus_manifest.yaml"
        )

        snapshot_hash = await self._ensure_snapshot(
            snapshot_id=corpus_snapshot_id,
            corpus_manifest_path=resolved_corpus_manifest,
        )

        suite = GoldenSuiteManifest.model_validate_json(
            resolved_suite.read_text(encoding="utf-8")
        )

        retrieval_cases: list[RetrievalCaseEval] = []
        decision_preds: list[CasePrediction] = []
        latencies_list: list[StageLatenciesMs] = []
        case_rows: list[EvalCaseResultRow] = []
        v1_verdicts_by_case: dict[str, VerdictStatus] = {}
        cases_by_id: dict[str, GoldenPacketCase] = {c.case_id: c for c in suite.cases}

        run_id = f"eval-{uuid.uuid4().hex[:12]}"

        for case in suite.cases:
            report, merged_clauses = await self._audit_golden_case_isolated(
                case=case,
                snapshot_id=corpus_snapshot_id,
            )
            v1_verdicts_by_case[case.case_id] = report.overall_verdict
            latencies_list.append(report.latencies)

            ret_case = RetrievalCaseEval(
                case_id=case.case_id,
                language=case.language,
                expected_targets=case.expected_retrieval_targets,
                retrieved_clauses=merged_clauses,
            )
            retrieval_cases.append(ret_case)
            r5, r10, ndcg10, xref_cov = score_single_retrieval_case(ret_case)

            all_citations = [c for f in report.findings for c in f.citations]
            cit_verified_rate = (
                sum(1 for c in all_citations if c.verified) / len(all_citations)
                if all_citations
                else 1.0
            )
            decision_preds.append(
                CasePrediction(
                    case_id=case.case_id,
                    predicted=report.overall_verdict,
                    expected=case.expected_overall_verdict,
                    citation_verified_rate=cit_verified_rate,
                    language=case.language,
                )
            )

            is_false_clearance = (
                case.expected_overall_verdict in _NON_PASS_VERDICTS
                and report.overall_verdict == VerdictStatus.PASS
            )
            predicted_obligations = {f.obligation_id: f.verdict.value for f in report.findings}
            expected_obligations = {
                o.obligation_id: o.expected_verdict.value for o in case.expected_obligations
            }

            case_rows.append(
                EvalCaseResultRow(
                    id=f"{run_id}::{case.case_id}",
                    eval_run_id=run_id,
                    case_id=case.case_id,
                    language=case.language,
                    predicted_verdict=report.overall_verdict.value,
                    expected_verdict=case.expected_overall_verdict.value,
                    false_clearance=is_false_clearance,
                    retrieval_recall_at_5=r5,
                    retrieval_recall_at_10=r10,
                    xref_completeness=xref_cov,
                    citation_verified_rate=cit_verified_rate,
                    latencies_json=report.latencies.model_dump(mode="json"),
                    details_json={
                        "category": case.category,
                        "ndcg_at_10": ndcg10,
                        "predicted_obligations": predicted_obligations,
                        "expected_obligations": expected_obligations,
                        "finding_count": len(report.findings),
                    },
                )
            )

        layer1_metrics = score_retrieval_layer(retrieval_cases)
        layer2_metrics = score_decision_layer(decision_preds)
        latencies_summary = summarize_stage_latencies(latencies_list)

        drift_flip_accuracy: float | None = None
        if include_drift:
            drift = DriftManifest.model_validate_json(
                resolved_drift_manifest.read_text(encoding="utf-8")
            )
            patched_md = resolved_drift_patch.read_text(encoding="utf-8")
            await self._ensure_snapshot(
                snapshot_id=drift.to_snapshot_id,
                corpus_manifest_path=resolved_corpus_manifest,
                patch_markdown=("GAC-GEP-45", "GEP-45-Sec-3", patched_md),
            )
            correct_drift = 0
            for exp in drift.expectations:
                case_obj = cases_by_id.get(exp.case_id)
                if case_obj is None:
                    continue
                v1_pred = v1_verdicts_by_case.get(exp.case_id)
                v2_report, _ = await self._audit_golden_case_isolated(
                    case=case_obj,
                    snapshot_id=drift.to_snapshot_id,
                )
                if v1_pred == exp.v1_verdict and v2_report.overall_verdict == exp.v2_verdict:
                    correct_drift += 1
            drift_flip_accuracy = (
                correct_drift / len(drift.expectations) if drift.expectations else 1.0
            )

        layer3_metrics: Layer3Metrics | None = None
        if resolved_calibration.is_file():
            cal_items = [
                QaCalibrationItem.model_validate(json.loads(line))
                for line in resolved_calibration.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if cal_items:
                layer3_metrics = await calibrate_judge(cal_items, llm_port=self._llm_port)

        git_sha, dirty_worktree = _get_git_metadata(self._repo_root)
        now = datetime.now(UTC)

        record = EvalRunRecord(
            run_id=run_id,
            suite_name=suite.suite_name,
            git_sha=git_sha,
            dirty_worktree=dirty_worktree,
            corpus_snapshot_id=corpus_snapshot_id,
            corpus_snapshot_hash=snapshot_hash,
            playbook_version=self._playbook_registry.version,
            retrieval_profile=self._retrieval_port.profile,
            llm_model=self._llm_port.model_id,
            layer1=layer1_metrics,
            layer2=layer2_metrics,
            layer3=layer3_metrics,
            drift_flip_accuracy=drift_flip_accuracy,
            stage_latencies_summary=latencies_summary,
            total_tokens=0,
            estimated_cost_usd=0.0,
            created_at=now,
        )

        async with self._session_factory() as session, session.begin():
            session.add(
                EvalRunRow(
                    id=record.run_id,
                    suite_name=record.suite_name,
                    git_sha=record.git_sha,
                    dirty_worktree=record.dirty_worktree,
                    corpus_snapshot_id=record.corpus_snapshot_id,
                    corpus_snapshot_hash=record.corpus_snapshot_hash,
                    playbook_version=record.playbook_version,
                    retrieval_profile=record.retrieval_profile.value,
                    llm_model=record.llm_model,
                    layer1_metrics_json=record.layer1.model_dump(mode="json"),
                    layer2_metrics_json=record.layer2.model_dump(mode="json"),
                    layer3_metrics_json=(
                        record.layer3.model_dump(mode="json")
                        if record.layer3 is not None
                        else None
                    ),
                    drift_flip_accuracy=record.drift_flip_accuracy,
                    stage_latencies_summary_json=record.stage_latencies_summary,
                    total_tokens=record.total_tokens,
                    estimated_cost_usd=record.estimated_cost_usd,
                    created_at=record.created_at,
                )
            )
            for c_row in case_rows:
                session.add(c_row)

        return record
