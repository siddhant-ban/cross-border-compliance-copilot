"""Layer 1 deterministic retrieval and 1-hop cross-reference metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, Field

from compliance_copilot.audit.schemas import ExpectedRetrievalTarget
from compliance_copilot.retrieval.retriever import RetrievedClause


class RetrievalCaseEval(BaseModel):
    """Input bundle for evaluating Layer 1 retrieval quality on one golden case."""

    case_id: str
    language: str = "en"
    expected_targets: list[ExpectedRetrievalTarget] = Field(default_factory=list)
    retrieved_clauses: list[RetrievedClause] = Field(default_factory=list)


class Layer1Metrics(BaseModel):
    """Aggregate Layer 1 deterministic retrieval metrics."""

    recall_at_5: float
    recall_at_10: float
    ndcg_at_10: float
    xref_completeness: float
    fr_en_recall_delta: float


def _clause_matches_target(clause: RetrievedClause, target: ExpectedRetrievalTarget) -> bool:
    if clause.doc_id != target.doc_id:
        return False
    c_sec = clause.section_id.strip()
    t_sec = target.section_id.strip()
    if not t_sec:
        return True
    return c_sec == t_sec or c_sec.startswith(t_sec) or t_sec.startswith(c_sec)


def _dedupe_clauses(clauses: Sequence[RetrievedClause]) -> list[RetrievedClause]:
    seen: set[tuple[str, str]] = set()
    deduped: list[RetrievedClause] = []
    for clause in clauses:
        key = (clause.doc_id, clause.section_id)
        if key not in seen:
            seen.add(key)
            deduped.append(clause)
    return deduped


def _xref_matches_clause(clause: RetrievedClause, req_xref_id: str) -> bool:
    req = req_xref_id.strip()
    if not req:
        return False
    c_sec = clause.section_id.strip()
    c_doc = clause.doc_id.strip()
    return (
        c_sec == req
        or c_doc == req
        or c_sec.startswith(req)
        or req.startswith(c_sec)
    )


def score_single_retrieval_case(case: RetrievalCaseEval) -> tuple[float, float, float, float]:
    """Compute (recall@5, recall@10, ndcg@10, xref_completeness) for a single case."""
    ranked = _dedupe_clauses(case.retrieved_clauses)
    targets = case.expected_targets

    if not targets:
        recall_at_5 = 1.0
        recall_at_10 = 1.0
        ndcg_at_10 = 1.0
    else:
        top5 = ranked[:5]
        top10 = ranked[:10]

        hits_5 = sum(
            1 for tgt in targets if any(_clause_matches_target(cl, tgt) for cl in top5)
        )
        hits_10 = sum(
            1 for tgt in targets if any(_clause_matches_target(cl, tgt) for cl in top10)
        )
        recall_at_5 = hits_5 / len(targets)
        recall_at_10 = hits_10 / len(targets)

        matched_targets: set[int] = set()
        dcg = 0.0
        for rank_idx, clause in enumerate(top10, start=1):
            rel = 0.0
            for t_idx, tgt in enumerate(targets):
                if t_idx not in matched_targets and _clause_matches_target(clause, tgt):
                    matched_targets.add(t_idx)
                    rel = 1.0
                    break
            if rel > 0.0:
                dcg += rel / math.log2(rank_idx + 1)

        ideal_k = min(10, len(targets))
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_k + 1))
        ndcg_at_10 = dcg / idcg if idcg > 0.0 else 1.0

    required_xrefs = {
        sec_id.strip()
        for tgt in targets
        for sec_id in tgt.required_xref_section_ids
        if sec_id.strip()
    }
    if not required_xrefs:
        xref_completeness = 1.0
    else:
        found_xrefs = {
            req
            for req in required_xrefs
            if any(_xref_matches_clause(cl, req) for cl in ranked)
        }
        xref_completeness = len(found_xrefs) / len(required_xrefs)

    return recall_at_5, recall_at_10, ndcg_at_10, xref_completeness


def score_retrieval_layer(cases: Sequence[RetrievalCaseEval]) -> Layer1Metrics:
    """Compute aggregate Layer 1 retrieval metrics across golden cases."""
    if not cases:
        return Layer1Metrics(
            recall_at_5=0.0,
            recall_at_10=0.0,
            ndcg_at_10=0.0,
            xref_completeness=1.0,
            fr_en_recall_delta=0.0,
        )

    r5_vals: list[float] = []
    r10_vals: list[float] = []
    ndcg_vals: list[float] = []
    fr_r10: list[float] = []
    en_r10: list[float] = []
    xref_case_passes: list[float] = []

    for case in cases:
        r5, r10, ndcg, xref_cov = score_single_retrieval_case(case)
        r5_vals.append(r5)
        r10_vals.append(r10)
        ndcg_vals.append(ndcg)

        if case.language.lower() == "fr":
            fr_r10.append(r10)
        elif case.language.lower() == "en":
            en_r10.append(r10)

        has_required_xrefs = any(
            bool(tgt.required_xref_section_ids) for tgt in case.expected_targets
        )
        if has_required_xrefs:
            xref_case_passes.append(1.0 if xref_cov >= 1.0 - 1e-9 else 0.0)

    xref_completeness = (
        sum(xref_case_passes) / len(xref_case_passes) if xref_case_passes else 1.0
    )
    fr_en_delta = (
        (sum(fr_r10) / len(fr_r10)) - (sum(en_r10) / len(en_r10))
        if fr_r10 and en_r10
        else 0.0
    )

    return Layer1Metrics(
        recall_at_5=sum(r5_vals) / len(r5_vals),
        recall_at_10=sum(r10_vals) / len(r10_vals),
        ndcg_at_10=sum(ndcg_vals) / len(ndcg_vals),
        xref_completeness=xref_completeness,
        fr_en_recall_delta=fr_en_delta,
    )
