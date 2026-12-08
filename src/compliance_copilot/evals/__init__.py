"""3-layer sovereign evaluation harness, Cohen's kappa judge, and CI regression gate."""

from compliance_copilot.evals.gate import GateVerdict, evaluate_regression_gate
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
    QaRubricScore,
    calibrate_judge,
    cohens_kappa,
    score_qa_layer,
)
from compliance_copilot.evals.runner import (
    EvalRunner,
    EvalRunRecord,
    StageLatencySummary,
    compute_run_diff,
    infer_document_role,
    list_eval_runs,
    load_eval_run,
)

__all__ = [
    "CasePrediction",
    "EvalRunRecord",
    "EvalRunner",
    "GateVerdict",
    "Layer1Metrics",
    "Layer2Metrics",
    "Layer3Metrics",
    "QaRubricScore",
    "RetrievalCaseEval",
    "StageLatencySummary",
    "calibrate_judge",
    "cohens_kappa",
    "compute_run_diff",
    "evaluate_regression_gate",
    "infer_document_role",
    "list_eval_runs",
    "load_eval_run",
    "score_decision_layer",
    "score_qa_layer",
    "score_retrieval_layer",
    "score_single_retrieval_case",
]
