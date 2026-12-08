"""Shared Pydantic audit, verifier, playbook, and evaluation schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from compliance_copilot.domain.models import Authority, CitationSpan, VerdictStatus


class TransactionProfile(BaseModel):
    direction: Literal["import", "export"]
    product_kind: Literal["hardware", "software", "hybrid"]
    origin_country: str = "CA"
    destination_country: str = "US"
    cusma_claimed: bool = False
    is_us_origin_item: bool = False
    end_user_type: Literal["commercial", "consumer", "government", "military", "unknown"] = (
        "commercial"
    )
    language: Literal["en", "fr"] = "en"


class ExtractedContract(BaseModel):
    royalty_required: bool = False
    mandatory_software_royalty_cad: float = 0.0
    assist_value_cad: float = 0.0
    incoterm: str | None = None
    governing_law: str | None = None
    evidence_quotes: list[str] = Field(default_factory=list)


class ExtractedCommercialInvoice(BaseModel):
    declared_value_cad: float | None = None
    currency: str = "CAD"
    includes_software_royalty: bool = False
    includes_assists: bool = False
    exporter_name: str | None = None
    importer_name: str | None = None
    hs_tariff_code: str | None = None
    country_of_origin: str | None = None
    description_of_goods: str | None = None


class ExtractedCusmaCertificate(BaseModel):
    certifier_role: Literal["importer", "exporter", "producer"] | None = None
    certifier_name: str | None = None
    certifier_title: str | None = None
    exporter_name: str | None = None
    producer_name: str | None = None
    importer_name: str | None = None
    hs_classification: str | None = None
    origin_criterion: str | None = None
    blanket_period: str | None = None
    authorized_signature_date: str | None = None


class ExtractedTechSpec(BaseModel):
    uses_encryption: bool = False
    symmetric_key_bits: int | None = None
    is_mass_market_retail: bool | None = None
    is_custom_bespoke_crypto: bool = False
    eccn_or_ecl_hint: str | None = None
    encryption_description: str | None = None


class ExtractedBomSummary(BaseModel):
    transaction_value_cad: float | None = None
    net_cost_cad: float | None = None
    non_originating_value_cad: float | None = None
    hs_tariff_change_satisfied: bool | None = None


class ExtractedDealPacket(BaseModel):
    session_id: str = ""
    transaction: TransactionProfile
    contract: ExtractedContract | None = None
    invoice: ExtractedCommercialInvoice | None = None
    cusma_certificate: ExtractedCusmaCertificate | None = None
    tech_spec: ExtractedTechSpec | None = None
    bom: ExtractedBomSummary | None = None
    raw_sections_by_doc: dict[str, str] = Field(default_factory=dict)


class DeterministicCheckResult(BaseModel):
    rule_id: str
    authority: Authority
    rule_title: str
    verdict: VerdictStatus
    severity: Literal["critical", "high", "medium", "low"] = "high"
    rationale: str
    remediation: str | None = None
    evidence_facts: dict[str, Any] = Field(default_factory=dict)
    target_section_ids: list[str] = Field(default_factory=list)


class PlaybookObligation(BaseModel):
    obligation_id: str
    authority: Authority
    title: str
    severity: Literal["critical", "high", "medium", "low"] = "high"
    query_hint: str
    deterministic_rule_ids: list[str] = Field(default_factory=list)
    requires_llm_adjudication: bool = False


class CitationClaim(BaseModel):
    doc_id: str
    section_id: str
    verbatim_quote: str


class CandidateFinding(BaseModel):
    obligation_id: str
    authority: Authority = Authority.GAC
    rule_title: str = ""
    verdict: VerdictStatus
    severity: Literal["critical", "high", "medium", "low"] = "high"
    rationale: str
    remediation: str | None = None
    citations: list[CitationClaim] = Field(default_factory=list)


class VerifiedFinding(BaseModel):
    obligation_id: str
    authority: Authority
    rule_title: str
    verdict: VerdictStatus
    severity: Literal["critical", "high", "medium", "low"] = "high"
    rationale: str
    remediation: str | None = None
    citations: list[CitationSpan] = Field(default_factory=list)
    downgrade_reason: str | None = None


class ExpectedRetrievalTarget(BaseModel):
    doc_id: str
    section_id: str
    required_xref_section_ids: list[str] = Field(default_factory=list)


class ExpectedObligationVerdict(BaseModel):
    obligation_id: str
    expected_verdict: VerdictStatus
    is_critical: bool = False


class GoldenPacketCase(BaseModel):
    case_id: str
    title: str
    category: Literal[
        "compliant_control",
        "subtle_violation",
        "omission_ambiguity",
        "fr_en_cross_lingual",
    ]
    language: Literal["en", "fr"] = "en"
    packet_dir: str
    document_files: list[str]
    transaction: TransactionProfile
    expected_overall_verdict: VerdictStatus
    expected_obligations: list[ExpectedObligationVerdict]
    expected_retrieval_targets: list[ExpectedRetrievalTarget]
    notes: str = ""


class GoldenSuiteManifest(BaseModel):
    suite_name: str = "golden_suite_v1"
    version: str = "1.0"
    cases: list[GoldenPacketCase]


class DriftCaseExpectation(BaseModel):
    case_id: str
    v1_verdict: VerdictStatus
    v2_verdict: VerdictStatus
    must_flip: bool
    reason: str


class DriftManifest(BaseModel):
    from_snapshot_id: str = "snap-v1"
    to_snapshot_id: str = "snap-v2"
    expectations: list[DriftCaseExpectation]


class QaCalibrationItem(BaseModel):
    item_id: str
    session_id: str
    question: str
    answer: str
    cited_texts: list[str]
    human_groundedness: bool
    human_completeness: bool
    human_actionability: bool
