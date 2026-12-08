"""Wave 5 TDD Tests (Task 8): 3-Layer Sovereign EvalHarness, Cohen's kappa & CLI."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import AsyncQdrantClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from typer.testing import CliRunner

from compliance_copilot.adapters.bge_http_adapter import DeterministicFakeRetrievalAdapter
from compliance_copilot.adapters.s3_object_store import InMemoryObjectStore
from compliance_copilot.adapters.vllm_adapter import (
    DeterministicFallbackLlmAdapter,
    ScriptedLlmAdapter,
)
from compliance_copilot.audit.schemas import (
    ExpectedRetrievalTarget,
    QaCalibrationItem,
)
from compliance_copilot.cli import app as cli_app
from compliance_copilot.config import Settings, SovereigntyViolationError
from compliance_copilot.db.models import (
    AuditSessionRow,
    CorpusSnapshotRow,
    EvalCaseResultRow,
    EvalRunRow,
)
from compliance_copilot.domain.models import (
    Authority,
    RetrievalProfile,
    SovereignMode,
    VerdictStatus,
)
from compliance_copilot.evals import (
    CasePrediction,
    EvalRunner,
    EvalRunRecord,
    GateVerdict,
    Layer1Metrics,
    Layer2Metrics,
    Layer3Metrics,
    QaRubricScore,
    RetrievalCaseEval,
    StageLatencySummary,
    calibrate_judge,
    cohens_kappa,
    compute_run_diff,
    evaluate_regression_gate,
    score_decision_layer,
    score_qa_layer,
    score_retrieval_layer,
)
from compliance_copilot.retrieval.retriever import RetrievedClause

REPO_ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_SLICE_PATH = REPO_ROOT / "data" / "evals" / "judge_calibration_slice.jsonl"


def _make_clause(
    doc_id: str,
    section_id: str,
    score: float = 0.9,
    authority: Authority = Authority.CBSA,
    via_xref_from: str | None = None,
) -> RetrievedClause:
    return RetrievedClause(
        chunk_id=f"chunk:{doc_id}:{section_id}",
        doc_id=doc_id,
        authority=authority,
        section_id=section_id,
        heading_path=[doc_id, section_id],
        page_start=1,
        text=f"Clause text for {doc_id} {section_id}",
        parent_text=f"Parent section text for {doc_id} {section_id}",
        score=score,
        via_xref_from=via_xref_from,
    )


class TestLayer1RetrievalMetrics:
    def test_score_retrieval_layer_computes_recall_ndcg_xref_and_fr_en_delta(self) -> None:
        en_case = RetrievalCaseEval(
            case_id="case-en-1",
            language="en",
            expected_targets=[
                ExpectedRetrievalTarget(
                    doc_id="CBSA-D13-4-7",
                    section_id="D13-4-7",
                    required_xref_section_ids=["D13-11-6"],
                ),
                ExpectedRetrievalTarget(
                    doc_id="CBSA-D1-4-1",
                    section_id="D1-4-1",
                    required_xref_section_ids=[],
                ),
            ],
            retrieved_clauses=[
                _make_clause("CBSA-D13-4-7", "D13-4-7", score=0.95),
                _make_clause("CBSA-D1-4-1", "D1-4-1", score=0.90),
                _make_clause(
                    "CBSA-D13-11-6",
                    "D13-11-6",
                    score=0.81,
                    via_xref_from="D13-4-7",
                ),
            ],
        )

        # FR case hits 1 of 2 targets in top 5 (at rank 1), 2nd target at rank 7, and misses xref
        fr_clauses = [
            _make_clause("GAC-ECL-5-2", "5-2.A.2", score=0.95, authority=Authority.GAC),
            _make_clause("CBSA-D1-4-1", "D1-4-1", score=0.80),
            _make_clause("CBSA-D11-4-2", "D11-4-2", score=0.79),
            _make_clause("CUSMA-4", "CUSMA-4", score=0.78, authority=Authority.CUSMA),
            _make_clause("CUSMA-5", "CUSMA-5", score=0.77, authority=Authority.CUSMA),
            _make_clause("CUSMA-19", "CUSMA-19", score=0.76, authority=Authority.CUSMA),
            _make_clause("GAC-GEP-45", "GEP-45-Sec-3", score=0.75, authority=Authority.GAC),
        ]
        fr_case = RetrievalCaseEval(
            case_id="case-fr-1",
            language="fr",
            expected_targets=[
                ExpectedRetrievalTarget(
                    doc_id="GAC-ECL-5-2",
                    section_id="5-2.A.2",
                    required_xref_section_ids=["GEP-45-Sec-3", "GAC-GEP-41"],
                ),
                ExpectedRetrievalTarget(
                    doc_id="GAC-GEP-45",
                    section_id="GEP-45-Sec-3",
                    required_xref_section_ids=[],
                ),
            ],
            retrieved_clauses=fr_clauses,
        )

        metrics = score_retrieval_layer([en_case, fr_case])
        assert isinstance(metrics, Layer1Metrics)
        assert metrics.recall_at_5 == pytest.approx((1.0 + 0.5) / 2.0)
        assert metrics.recall_at_10 == pytest.approx(1.0)
        # EN NDCG@10 == 1.0 (ranks 1 and 2)
        # FR DCG@10 = 1/log2(2) + 1/log2(8), IDCG = 1/log2(2) + 1/log2(3)
        expected_fr_ndcg = (1.0 / math.log2(2) + 1.0 / math.log2(8)) / (
            1.0 / math.log2(2) + 1.0 / math.log2(3)
        )
        assert metrics.ndcg_at_10 == pytest.approx((1.0 + expected_fr_ndcg) / 2.0)
        # 1 of 2 cases with required xrefs satisfies all required xrefs
        assert metrics.xref_completeness == pytest.approx(0.5)
        assert metrics.fr_en_recall_delta == pytest.approx(0.0)


class TestLayer2DecisionMetricsAndGate:
    def test_score_decision_layer_and_false_clearance_and_recall_drop_gates(self) -> None:
        perfect_preds = [
            CasePrediction(
                case_id="c1",
                predicted=VerdictStatus.PASS,
                expected=VerdictStatus.PASS,
                citation_verified_rate=1.0,
            ),
            CasePrediction(
                case_id="c2",
                predicted=VerdictStatus.FAIL,
                expected=VerdictStatus.FAIL,
                citation_verified_rate=1.0,
            ),
            CasePrediction(
                case_id="c3",
                predicted=VerdictStatus.INSUFFICIENT_EVIDENCE,
                expected=VerdictStatus.INSUFFICIENT_EVIDENCE,
                citation_verified_rate=1.0,
            ),
            CasePrediction(
                case_id="c4",
                predicted=VerdictStatus.REQUIRES_EXPERT_RULING,
                expected=VerdictStatus.REQUIRES_EXPERT_RULING,
                citation_verified_rate=1.0,
            ),
        ]
        baseline_l2 = score_decision_layer(perfect_preds)
        assert isinstance(baseline_l2, Layer2Metrics)
        assert baseline_l2.false_clearance_rate == 0.0
        assert baseline_l2.critical_violation_recall == 1.0
        assert baseline_l2.omission_recall == 1.0
        assert baseline_l2.verdict_macro_f1 == pytest.approx(1.0)
        assert baseline_l2.abstention_f1 == pytest.approx(1.0)
        assert baseline_l2.citation_verification_rate == pytest.approx(1.0)

        # Introduce a false clearance (expected FAIL -> predicted PASS)
        fc_preds = [
            perfect_preds[0],
            CasePrediction(
                case_id="c2",
                predicted=VerdictStatus.PASS,
                expected=VerdictStatus.FAIL,
                citation_verified_rate=0.5,
            ),
            perfect_preds[2],
            perfect_preds[3],
        ]
        fc_l2 = score_decision_layer(fc_preds)
        # 1 false clearance out of 3 non-PASS ground truth cases
        assert fc_l2.false_clearance_rate == pytest.approx(1.0 / 3.0)
        assert fc_l2.critical_violation_recall == pytest.approx(0.0)
        assert fc_l2.citation_verification_rate == pytest.approx(0.875)

        now = datetime.now(UTC)
        dummy_l1 = Layer1Metrics(
            recall_at_5=1.0,
            recall_at_10=1.0,
            ndcg_at_10=1.0,
            xref_completeness=1.0,
            fr_en_recall_delta=0.0,
        )
        dummy_l3 = Layer3Metrics(
            groundedness_rate=0.9,
            completeness_rate=0.8,
            actionability_rate=0.7,
            judge_calibration_kappa=0.85,
        )
        baseline_run = EvalRunRecord(
            run_id="run-baseline",
            suite_name="golden_suite_v1",
            git_sha="abc1234",
            dirty_worktree=False,
            corpus_snapshot_id="snap-v1",
            corpus_snapshot_hash="hash1",
            playbook_version="v1",
            retrieval_profile=RetrievalProfile.BGE_M3,
            llm_model="deterministic-fallback-v1",
            layer1=dummy_l1,
            layer2=baseline_l2,
            layer3=dummy_l3,
            drift_flip_accuracy=1.0,
            stage_latencies_summary={"total_ms": {"p50_ms": 10.0, "p95_ms": 20.0}},
            created_at=now,
        )
        assert evaluate_regression_gate(baseline_run).passed is True

        # Gate fails on false clearance > 0.0
        fc_run = baseline_run.model_copy(update={"run_id": "run-fc", "layer2": fc_l2})
        fc_verdict = evaluate_regression_gate(fc_run, baseline=baseline_run)
        assert isinstance(fc_verdict, GateVerdict)
        assert fc_verdict.passed is False
        assert any("false_clearance" in r.lower() for r in fc_verdict.reasons)

        # Gate fails on critical_violation_recall drop > 0.02 vs baseline
        drop_l2 = baseline_l2.model_copy(update={"critical_violation_recall": 0.90})
        drop_run = baseline_run.model_copy(update={"run_id": "run-drop", "layer2": drop_l2})
        drop_verdict = evaluate_regression_gate(drop_run, baseline=baseline_run)
        assert drop_verdict.passed is False
        assert any("critical_violation_recall" in r.lower() for r in drop_verdict.reasons)

        # Gate fails on low kappa and drift < 1.0
        low_kappa_l3 = dummy_l3.model_copy(update={"judge_calibration_kappa": 0.60})
        drift_fail_run = baseline_run.model_copy(
            update={
                "run_id": "run-drift-kappa",
                "layer3": low_kappa_l3,
                "drift_flip_accuracy": 0.8,
            }
        )
        dk_verdict = evaluate_regression_gate(drift_fail_run)
        assert dk_verdict.passed is False
        assert any("drift" in r.lower() for r in dk_verdict.reasons)
        assert any("kappa" in r.lower() for r in dk_verdict.reasons)


class TestLayer3KappaAndCalibration:
    def test_cohens_kappa_edge_cases(self) -> None:
        assert cohens_kappa([True, True, True], [True, True, True]) == pytest.approx(1.0)
        assert cohens_kappa(
            [True, False, True, False], [True, False, True, False]
        ) == pytest.approx(1.0)
        # Pure chance agreement on balanced labels -> kappa = 0.0
        assert cohens_kappa(
            [True, True, False, False], [True, False, True, False]
        ) == pytest.approx(0.0)
        with pytest.raises(ValueError):
            cohens_kappa([True, False], [True])

    async def test_calibrate_judge_achieves_kappa_ge_075_on_real_slice_offline(self) -> None:
        items = [
            QaCalibrationItem.model_validate(json.loads(line))
            for line in CALIBRATION_SLICE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(items) == 20

        metrics = await calibrate_judge(items, llm_port=DeterministicFallbackLlmAdapter())
        assert isinstance(metrics, Layer3Metrics)
        assert metrics.judge_calibration_kappa >= 0.75
        assert 0.0 < metrics.groundedness_rate <= 1.0
        assert 0.0 < metrics.completeness_rate <= 1.0
        assert 0.0 < metrics.actionability_rate <= 1.0

    async def test_calibrate_judge_uses_live_llm_port_when_provided(self) -> None:
        items = [
            QaCalibrationItem.model_validate(json.loads(line))
            for line in CALIBRATION_SLICE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ][:4]

        def _handler(_sys: str, user_prompt: str, schema: type[Any]) -> QaRubricScore:
            # Echo matching item_id from prompt
            matched = next(i for i in items if i.item_id in user_prompt)
            return QaRubricScore(
                item_id=matched.item_id,
                groundedness=matched.human_groundedness,
                completeness=matched.human_completeness,
                actionability=matched.human_actionability,
                rationale="Scripted LLM judge verdict.",
            )

        scripted_llm = ScriptedLlmAdapter(handlers={QaRubricScore: _handler})
        metrics = await calibrate_judge(items, llm_port=scripted_llm)
        assert len(scripted_llm.calls) == 4
        assert metrics.judge_calibration_kappa == pytest.approx(1.0)
        assert score_qa_layer(
            [
                QaRubricScore(
                    item_id=i.item_id,
                    groundedness=i.human_groundedness,
                    completeness=i.human_completeness,
                    actionability=i.human_actionability,
                )
                for i in items
            ],
            ground_truth=items,
        ).judge_calibration_kappa == pytest.approx(1.0)


class TestEvalRunnerEndToEndAndDiff:
    async def test_eval_runner_runs_all_16_golden_packets_drift_and_persists_ledger(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
        store = InMemoryObjectStore()
        qdrant = AsyncQdrantClient(":memory:")
        adapter = DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3)
        llm_port = DeterministicFallbackLlmAdapter()

        runner = EvalRunner(
            settings=settings,
            session_factory=db_session_factory,
            qdrant=qdrant,
            object_store=store,
            retrieval_port=adapter,
            llm_port=llm_port,
            repo_root=REPO_ROOT,
        )

        record = await runner.run_suite(corpus_snapshot_id="snap-v1", include_drift=True)
        assert isinstance(record, EvalRunRecord)
        assert record.corpus_snapshot_id == "snap-v1"
        assert record.retrieval_profile == RetrievalProfile.BGE_M3
        assert record.llm_model == llm_port.model_id
        assert record.layer2.false_clearance_rate == 0.0
        assert record.layer2.critical_violation_recall == 1.0
        assert record.layer2.omission_recall == 1.0
        assert record.drift_flip_accuracy == 1.0
        assert record.layer1.recall_at_10 > 0.0
        assert record.layer3 is not None
        assert record.layer3.judge_calibration_kappa >= 0.75
        assert "total_ms" in record.stage_latencies_summary
        total_lat = StageLatencySummary.model_validate(record.stage_latencies_summary["total_ms"])
        assert total_lat.p50_ms >= 0.0
        assert total_lat.p95_ms >= total_lat.p50_ms

        gate_verdict = evaluate_regression_gate(record)
        assert gate_verdict.passed is True

        # Verify zero stray audit sessions or session ObjectStore keys remain
        assert await store.list_prefix("sessions/") == []
        async with db_session_factory() as session:
            session_count = await session.scalar(select(func.count()).select_from(AuditSessionRow))
            assert session_count == 0
            snap_ids = set(
                (await session.scalars(select(CorpusSnapshotRow.id))).all()
            )
            assert {"snap-v1", "snap-v2"} <= snap_ids
            eval_run_rows = (await session.scalars(select(EvalRunRow))).all()
            assert len(eval_run_rows) == 1
            case_rows = (
                await session.scalars(
                    select(EvalCaseResultRow).where(EvalCaseResultRow.eval_run_id == record.run_id)
                )
            ).all()
            assert len(case_rows) == 16
            assert all(not r.false_clearance for r in case_rows)

        # Verify compute_run_diff between two runs
        second_record = record.model_copy(
            update={
                "run_id": "run-candidate-2",
                "layer1": record.layer1.model_copy(
                    update={"recall_at_10": max(0.0, record.layer1.recall_at_10 - 0.05)}
                ),
            }
        )
        diff = compute_run_diff(record, second_record)
        assert diff["run_a_id"] == record.run_id
        assert diff["run_b_id"] == "run-candidate-2"
        assert diff["layer1_deltas"]["recall_at_10"] == pytest.approx(-0.05)


class TestComplianceCli:
    def test_cli_ingest_audit_eval_run_diff_gate_and_enclave_guard(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        db_file = tmp_path / "cli_test.db"
        db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
        store = InMemoryObjectStore()
        qdrant = AsyncQdrantClient(":memory:")
        adapter = DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3)
        llm_port = DeterministicFallbackLlmAdapter()

        # Patch CLI runtime builder to use zero-infra SQLite + in-memory Qdrant/ObjectStore
        from compliance_copilot import cli as cli_mod
        from compliance_copilot.db.models import Base
        from compliance_copilot.db.session import (
            create_async_engine_from_url,
            create_session_factory,
        )

        async def _fake_runtime(
            settings: Settings,
            profile: RetrievalProfile,
        ) -> cli_mod.CliRuntime:
            if profile == RetrievalProfile.COHERE_V3:
                # Must enforce SovereignMode.ENCLAVE fail-closed guard
                from compliance_copilot.adapters.cohere_adapters import CohereRetrievalAdapter

                CohereRetrievalAdapter(settings)
            engine = create_async_engine_from_url(db_url)
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            sf = create_session_factory(engine)
            return cli_mod.CliRuntime(
                settings=settings,
                engine=engine,
                session_factory=sf,
                qdrant=qdrant,
                object_store=store,
                retrieval_port=adapter,
                llm_port=llm_port,
                owns_qdrant=False,
            )

        monkeypatch.setenv("SOVEREIGN_MODE", "enclave")
        monkeypatch.setattr(cli_mod, "_build_runtime", _fake_runtime)

        runner = CliRunner()

        # 1. Enclave fail-closed for cohere_v3
        cohere_res = runner.invoke(cli_app, ["ingest", "--profile", "cohere_v3"])
        assert cohere_res.exit_code != 0
        assert isinstance(cohere_res.exception, SovereigntyViolationError)

        # 2. Ingest snap-v1
        ingest_res = runner.invoke(
            cli_app,
            ["ingest", "--profile", "bge_m3", "--snapshot-label", "v1"],
        )
        assert ingest_res.exit_code == 0, ingest_res.output
        ingest_json = json.loads(ingest_res.stdout)
        assert ingest_json["corpus_snapshot_id"] == "snap-v1"
        assert ingest_json["document_count"] == 17

        # 3. Audit a single golden packet directory
        packet_dir = REPO_ROOT / "data" / "evals" / "packets" / "case-05-cbsa-omitted-royalty"
        audit_res = runner.invoke(
            cli_app,
            [
                "audit",
                str(packet_dir),
                "--direction",
                "import",
                "--product-kind",
                "hybrid",
                "--origin-country",
                "US",
                "--destination-country",
                "CA",
                "--profile",
                "bge_m3",
            ],
        )
        assert audit_res.exit_code == 0, audit_res.output
        audit_json = json.loads(audit_res.stdout)
        assert audit_json["overall_verdict"] == "FAIL"

        # 4. Run eval twice so eval diff and eval gate have baseline + candidate in Postgres ledger
        eval1 = runner.invoke(
            cli_app,
            ["eval", "run", "--profile", "bge_m3", "--include-drift"],
        )
        assert eval1.exit_code == 0, eval1.output
        eval1_json = json.loads(eval1.stdout)
        assert eval1_json["layer2"]["false_clearance_rate"] == 0.0
        assert eval1_json["drift_flip_accuracy"] == 1.0

        eval2 = runner.invoke(
            cli_app,
            ["eval", "run", "--profile", "bge_m3", "--include-drift"],
        )
        assert eval2.exit_code == 0, eval2.output

        # 5. eval diff (defaults to latest 2 runs)
        diff_res = runner.invoke(cli_app, ["eval", "diff"])
        assert diff_res.exit_code == 0, diff_res.output
        diff_json = json.loads(diff_res.stdout)
        assert "layer2_deltas" in diff_json

        # 6. eval gate (passes)
        gate_pass = runner.invoke(
            cli_app,
            ["eval", "gate", "--max-false-clearance", "0.0"],
        )
        assert gate_pass.exit_code == 0, gate_pass.output
        assert json.loads(gate_pass.stdout)["passed"] is True

        # 7. eval gate fails with non-zero exit when kappa threshold is impossible
        gate_fail = runner.invoke(
            cli_app,
            ["eval", "gate", "--max-false-clearance", "0.0", "--min-kappa", "1.01"],
        )
        assert gate_fail.exit_code != 0

    def test_cli_worker_lazy_imports_worker_module(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import sys
        import types

        captured: dict[str, Any] = {}

        async def _fake_run_worker(
            settings: Settings,
            once: bool = False,
            poll_interval: float = 1.0,
        ) -> None:
            captured["once"] = once
            captured["poll_interval"] = poll_interval
            captured["sovereign_mode"] = settings.sovereign_mode

        fake_worker_mod = types.ModuleType("compliance_copilot.worker")
        fake_worker_mod.run_worker = _fake_run_worker  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "compliance_copilot.worker", fake_worker_mod)

        runner = CliRunner()
        res = runner.invoke(cli_app, ["worker", "--once", "--poll-interval", "0.25"])
        assert res.exit_code == 0, res.output
        assert captured["once"] is True
        assert captured["poll_interval"] == pytest.approx(0.25)
        assert captured["sovereign_mode"] == SovereignMode.ENCLAVE
