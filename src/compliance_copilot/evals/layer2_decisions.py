"""Layer 2 deterministic decision, false-clearance, and citation verification metrics."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from compliance_copilot.domain.models import VerdictStatus

_NON_PASS_VERDICTS = frozenset(
    {
        VerdictStatus.FAIL,
        VerdictStatus.INSUFFICIENT_EVIDENCE,
        VerdictStatus.REQUIRES_EXPERT_RULING,
    }
)
_ABSTENTION_VERDICTS = frozenset(
    {
        VerdictStatus.INSUFFICIENT_EVIDENCE,
        VerdictStatus.REQUIRES_EXPERT_RULING,
    }
)


class CasePrediction(BaseModel):
    """Packet-level verdict prediction vs ground truth for Layer 2 evaluation."""

    case_id: str
    predicted: VerdictStatus
    expected: VerdictStatus
    citation_verified_rate: float = 1.0
    language: str = "en"


class Layer2Metrics(BaseModel):
    """Aggregate Layer 2 compliance decision metrics."""

    false_clearance_rate: float
    critical_violation_recall: float
    omission_recall: float
    verdict_macro_f1: float
    abstention_f1: float
    citation_verification_rate: float


def _binary_f1(tp: int, fp: int, fn: int, zero_div: float = 0.0) -> float:
    denom = (2 * tp) + fp + fn
    if denom == 0:
        return zero_div
    return (2 * tp) / denom


def score_decision_layer(predictions: Sequence[CasePrediction]) -> Layer2Metrics:
    """Compute Layer 2 verdict metrics deterministically across packet predictions."""
    if not predictions:
        return Layer2Metrics(
            false_clearance_rate=0.0,
            critical_violation_recall=1.0,
            omission_recall=1.0,
            verdict_macro_f1=0.0,
            abstention_f1=1.0,
            citation_verification_rate=1.0,
        )

    non_pass_gt = [p for p in predictions if p.expected in _NON_PASS_VERDICTS]
    false_clearance_count = sum(
        1 for p in non_pass_gt if p.predicted == VerdictStatus.PASS
    )
    false_clearance_rate = (
        false_clearance_count / len(non_pass_gt) if non_pass_gt else 0.0
    )

    fail_gt = [p for p in predictions if p.expected == VerdictStatus.FAIL]
    critical_violation_recall = (
        sum(1 for p in fail_gt if p.predicted == VerdictStatus.FAIL) / len(fail_gt)
        if fail_gt
        else 1.0
    )

    omission_gt = [p for p in predictions if p.expected in _ABSTENTION_VERDICTS]
    omission_recall = (
        sum(1 for p in omission_gt if p.predicted in _ABSTENTION_VERDICTS)
        / len(omission_gt)
        if omission_gt
        else 1.0
    )

    gt_classes = [v for v in VerdictStatus if any(p.expected == v for p in predictions)]
    f1_scores: list[float] = []
    for cls in gt_classes:
        tp = sum(1 for p in predictions if p.expected == cls and p.predicted == cls)
        fp = sum(1 for p in predictions if p.expected != cls and p.predicted == cls)
        fn = sum(1 for p in predictions if p.expected == cls and p.predicted != cls)
        f1_scores.append(_binary_f1(tp, fp, fn, zero_div=0.0))
    verdict_macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

    abs_tp = sum(
        1
        for p in predictions
        if p.expected in _ABSTENTION_VERDICTS and p.predicted in _ABSTENTION_VERDICTS
    )
    abs_fp = sum(
        1
        for p in predictions
        if p.expected not in _ABSTENTION_VERDICTS and p.predicted in _ABSTENTION_VERDICTS
    )
    abs_fn = sum(
        1
        for p in predictions
        if p.expected in _ABSTENTION_VERDICTS and p.predicted not in _ABSTENTION_VERDICTS
    )
    abstention_f1 = _binary_f1(abs_tp, abs_fp, abs_fn, zero_div=1.0)

    citation_verification_rate = sum(
        p.citation_verified_rate for p in predictions
    ) / len(predictions)

    return Layer2Metrics(
        false_clearance_rate=false_clearance_rate,
        critical_violation_recall=critical_violation_recall,
        omission_recall=omission_recall,
        verdict_macro_f1=verdict_macro_f1,
        abstention_f1=abstention_f1,
        citation_verification_rate=citation_verification_rate,
    )
