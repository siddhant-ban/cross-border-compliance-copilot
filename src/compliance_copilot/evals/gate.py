"""CI/CD regression gate enforcing zero false clearance, drift accuracy, and kappa floors."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from compliance_copilot.evals.runner import EvalRunRecord


class GateVerdict(BaseModel):
    """Outcome of evaluating a candidate EvalRunRecord against release thresholds."""

    passed: bool
    reasons: list[str] = Field(default_factory=list)
    candidate_run_id: str
    baseline_run_id: str | None = None


def evaluate_regression_gate(
    candidate: EvalRunRecord,
    baseline: EvalRunRecord | None = None,
    max_false_clearance: float = 0.0,
    min_kappa: float = 0.75,
    max_recall_drop: float = 0.02,
) -> GateVerdict:
    """Evaluate candidate eval run against non-negotiable compliance and drift thresholds."""
    reasons: list[str] = []

    if candidate.layer2.false_clearance_rate > max_false_clearance:
        reasons.append(
            f"false_clearance_rate {candidate.layer2.false_clearance_rate:.4f} exceeds "
            f"max_false_clearance {max_false_clearance:.4f}"
        )

    if candidate.drift_flip_accuracy is not None and candidate.drift_flip_accuracy < 1.0:
        reasons.append(
            f"drift_flip_accuracy {candidate.drift_flip_accuracy:.4f} is below required 1.0000"
        )

    if candidate.layer3 is not None and candidate.layer3.judge_calibration_kappa < min_kappa:
        reasons.append(
            f"judge_calibration_kappa {candidate.layer3.judge_calibration_kappa:.4f} is below "
            f"min_kappa {min_kappa:.4f}"
        )

    if baseline is not None:
        recall_drop = (
            baseline.layer2.critical_violation_recall
            - candidate.layer2.critical_violation_recall
        )
        if recall_drop > max_recall_drop + 1e-12:
            reasons.append(
                f"critical_violation_recall dropped by {recall_drop:.4f} "
                f"(baseline={baseline.layer2.critical_violation_recall:.4f}, "
                f"candidate={candidate.layer2.critical_violation_recall:.4f}, "
                f"max_recall_drop={max_recall_drop:.4f})"
            )

    return GateVerdict(
        passed=len(reasons) == 0,
        reasons=reasons,
        candidate_run_id=candidate.run_id,
        baseline_run_id=baseline.run_id if baseline is not None else None,
    )
