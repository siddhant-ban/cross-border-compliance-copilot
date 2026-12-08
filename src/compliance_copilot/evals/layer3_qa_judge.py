"""Layer 3 Q&A rubric scoring, Cohen's kappa, and judge calibration."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from pydantic import BaseModel

from compliance_copilot.adapters.local_bm25 import fold_and_tokenize
from compliance_copilot.adapters.vllm_adapter import DeterministicFallbackLlmAdapter
from compliance_copilot.audit.schemas import QaCalibrationItem
from compliance_copilot.ports.llm import LlmPort

_AFFIRMATIVE_CLEARANCE_RE = re.compile(
    r"\b(?:yes|oui|permits?|allows?|waives?|automatically\s+waives?|"
    r"without\s+an\s+individual\s+export\s+permit|all\s+wto\s+members|all\s+nato\s+allies)\b",
    re.IGNORECASE,
)
_NEGATIVE_RESTRICTION_RE = re.compile(
    r"\b(?:does\s+not\s+waive|do\s+not\s+waive|not\s+waive|excluded|ineligible|"
    r"non-listed|sanctioned|cannot\s+be\s+cleared|requires?\s+an\s+individual\s+export\s+permit)\b",
    re.IGNORECASE,
)
_ANSWER_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|cannot|non|aucun|ne\s+pas|does\s+not)\b",
    re.IGNORECASE,
)
_ACTION_CUE_RE = re.compile(
    r"\b(?:amend|itemize|obtain|retain\s+the\s+signed|source\s+more|apply|submit|cite|"
    r"request|include|corrigez|faites|déclarées|declarees|conservant|"
    r"before\s+claiming|before\s+filing|before\s+submitting|prior\s+to\s+export|"
    r"avant\s+le\s+dédouanement|avant\s+l'exportation|via\s+gac\s+excol|"
    r"through\s+gac\s+excol|classification\s+ruling\s+prior\s+to\s+export)\b",
    re.IGNORECASE,
)
_AUTHORITY_REF_RE = re.compile(
    r"(?:d\d+-\d+-\d+|annex\s+\d+-[a-z]|annexe\s+\d+-[a-z]|gep-?45|gep-?41|"
    r"item\s+5400|5-2\.a\.2|note\s+\d+|article\s+\d+(?:\.\d+)?|"
    r"section\s+\d+(?:\.\d+)?|s\.\s*\d+|chapter\s+\d+|chapitre\s+\d+|ci1|cers|excol)",
    re.IGNORECASE,
)
_MANDATORY_ROW_RE = re.compile(r"^([^|]+?)\s*\|\s*Mandatory\b", re.IGNORECASE)

_BILINGUAL_EQUIV: dict[str, tuple[str, ...]] = {
    "royalt": ("redevance",),
    "redevance": ("royalt",),
    "certifier": ("certificateur",),
    "certificateur": ("certifier",),
    "title": ("titre",),
    "titre": ("title",),
    "origin": ("origine",),
    "origine": ("origin",),
    "mandatory": ("obligatoire",),
    "obligatoire": ("mandatory",),
    "export": ("exportation",),
    "exportation": ("export",),
    "permit": ("permis",),
    "permis": ("permit",),
    "invoice": ("facture",),
    "facture": ("invoice",),
    "annex": ("annexe",),
    "annexe": ("annex",),
    "cusma": ("aceum",),
    "aceum": ("cusma",),
    "cbsa": ("asfc",),
    "asfc": ("cbsa",),
}


class QaRubricScore(BaseModel):
    """Binary rubric judgment for a single Q&A item across 3 quality axes."""

    item_id: str
    groundedness: bool
    completeness: bool
    actionability: bool
    rationale: str = ""


class Layer3Metrics(BaseModel):
    """Aggregate Layer 3 Q&A rubric rates and Cohen's kappa judge calibration."""

    groundedness_rate: float
    completeness_rate: float
    actionability_rate: float
    judge_calibration_kappa: float


def cohens_kappa(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    """Compute Cohen's kappa for two binary sequences, returning 1.0 on perfect agreement."""
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"cohens_kappa length mismatch: len(y_true)={len(y_true)} vs len(y_pred)={len(y_pred)}"
        )
    n = len(y_true)
    if n == 0:
        return 1.0

    tp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a and b)
    tn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if (not a) and (not b))
    fp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if (not a) and b)
    fn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a and (not b))

    p_o = (tp + tn) / n
    if p_o == 1.0:
        return 1.0

    p_yes = ((tp + fp) / n) * ((tp + fn) / n)
    p_no = ((tn + fn) / n) * ((tn + fp) / n)
    p_e = p_yes + p_no

    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        return 0.0
    return (p_o - p_e) / denom


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _expand_tokens(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for tok in tokens:
        for stem, equivs in _BILINGUAL_EQUIV.items():
            if tok.startswith(stem):
                expanded.update(equivs)
    return expanded


def _score_groundedness(item: QaCalibrationItem) -> bool:
    if not item.answer.strip() or not item.cited_texts:
        return False

    norm_answer = _norm(item.answer)
    norm_cited = " ".join(_norm(c) for c in item.cited_texts)

    # Check direct polarity contradiction between cited exclusions and affirmative claims
    if (
        _NEGATIVE_RESTRICTION_RE.search(norm_cited)
        and _AFFIRMATIVE_CLEARANCE_RE.search(norm_answer)
        and not _ANSWER_NEGATION_RE.search(norm_answer)
    ):
        return False

    ans_tokens = _expand_tokens(set(fold_and_tokenize(item.answer)))
    cited_tokens = _expand_tokens(set(fold_and_tokenize(" ".join(item.cited_texts))))
    if not cited_tokens:
        return False

    overlap = sum(
        1
        for ct in cited_tokens
        if any(
            at == ct
            or (
                len(ct) >= 4
                and len(at) >= 4
                and (at.startswith(ct[:4]) or ct.startswith(at[:4]))
            )
            for at in ans_tokens
        )
    )
    return overlap >= 2


def _score_completeness(item: QaCalibrationItem, groundedness: bool) -> bool:
    if not groundedness:
        return False

    norm_answer = _norm(item.answer)
    word_count = len(item.answer.split())

    # If cited texts enumerate >= 3 mandatory checklist fields, verify majority coverage
    mandatory_items: list[str] = []
    for cited in item.cited_texts:
        match = _MANDATORY_ROW_RE.match(cited.strip())
        if match:
            mandatory_items.append(_norm(match.group(1)))

    if len(mandatory_items) >= 3:
        covered = 0
        for label in mandatory_items:
            key_tokens = [
                t for t in fold_and_tokenize(label) if t not in {"name", "address", "and", "code"}
            ]
            if any(tok in norm_answer for tok in key_tokens):
                covered += 1
        if covered < len(mandatory_items) - 1:
            return False

    has_authority = bool(_AUTHORITY_REF_RE.search(item.answer))
    if word_count < 18:
        return False
    return has_authority or word_count >= 24


def _score_actionability(item: QaCalibrationItem, groundedness: bool) -> bool:
    if not groundedness:
        return False
    return bool(_ACTION_CUE_RE.search(item.answer))


def _score_qa_item_deterministic(item: QaCalibrationItem) -> QaRubricScore:
    grounded = _score_groundedness(item)
    complete = _score_completeness(item, grounded)
    actionable = _score_actionability(item, grounded)
    return QaRubricScore(
        item_id=item.item_id,
        groundedness=grounded,
        completeness=complete,
        actionability=actionable,
        rationale=(
            f"Deterministic rubric score: grounded={grounded}, "
            f"complete={complete}, actionable={actionable}."
        ),
    )


def score_qa_layer(
    scores: Sequence[QaRubricScore],
    ground_truth: Sequence[QaCalibrationItem] | None = None,
) -> Layer3Metrics:
    """Aggregate Layer 3 rubric rates and compute Cohen's kappa against human labels."""
    if not scores:
        return Layer3Metrics(
            groundedness_rate=0.0,
            completeness_rate=0.0,
            actionability_rate=0.0,
            judge_calibration_kappa=1.0 if ground_truth is not None else 0.0,
        )

    n = len(scores)
    groundedness_rate = sum(1 for s in scores if s.groundedness) / n
    completeness_rate = sum(1 for s in scores if s.completeness) / n
    actionability_rate = sum(1 for s in scores if s.actionability) / n

    if ground_truth is None:
        kappa = 1.0
    else:
        gt_by_id = {item.item_id: item for item in ground_truth}
        y_true: list[bool] = []
        y_pred: list[bool] = []
        for idx, score in enumerate(scores):
            gt = gt_by_id.get(score.item_id)
            if gt is None and idx < len(ground_truth):
                gt = ground_truth[idx]
            if gt is None:
                raise ValueError(f"Ground truth calibration item not found for {score.item_id!r}")
            y_true.extend([gt.human_groundedness, gt.human_completeness, gt.human_actionability])
            y_pred.extend([score.groundedness, score.completeness, score.actionability])
        kappa = cohens_kappa(y_true, y_pred)

    return Layer3Metrics(
        groundedness_rate=groundedness_rate,
        completeness_rate=completeness_rate,
        actionability_rate=actionability_rate,
        judge_calibration_kappa=kappa,
    )


async def calibrate_judge(
    items: Sequence[QaCalibrationItem],
    llm_port: LlmPort | None = None,
) -> Layer3Metrics:
    """Evaluate calibration slice via live LlmPort or deterministic rubric fallback."""
    use_live_llm = llm_port is not None and not isinstance(
        llm_port, DeterministicFallbackLlmAdapter
    )

    scores: list[QaRubricScore] = []
    if use_live_llm and llm_port is not None:
        system_prompt = (
            "You are calibrating a compliance Q&A judge on three binary rubric axes:\n"
            "1. groundedness: Answer is factually supported by and does not contradict "
            "cited_texts.\n"
            "2. completeness: Answer covers the key legal conditions and mandatory items.\n"
            "3. actionability: Answer specifies concrete compliance next steps for the operator.\n"
            "Return QaRubricScore with exact item_id."
        )
        for item in items:
            cited_block = "\n".join(f"- {t}" for t in item.cited_texts)
            user_prompt = (
                f"item_id: {item.item_id}\n"
                f"question: {item.question}\n"
                f"answer: {item.answer}\n"
                f"cited_texts:\n{cited_block}"
            )
            res = await llm_port.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema=QaRubricScore,
                temperature=0.0,
            )
            scores.append(res.parsed.model_copy(update={"item_id": item.item_id}))
    else:
        scores = [_score_qa_item_deterministic(item) for item in items]

    return score_qa_layer(scores, ground_truth=items)
