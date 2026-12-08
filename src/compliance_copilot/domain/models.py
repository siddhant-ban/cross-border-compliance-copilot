"""Cross-module enums and immutable/Pydantic domain contracts."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class SovereignMode(StrEnum):
    ENCLAVE = "enclave"
    DEV_HYBRID = "dev_hybrid"


class RetrievalProfile(StrEnum):
    BGE_M3 = "bge_m3"
    COHERE_V3 = "cohere_v3"

    @property
    def collection_name(self) -> str:
        if self == RetrievalProfile.BGE_M3:
            return "compliance_bge_m3"
        return "compliance_cohere_v3"


class Authority(StrEnum):
    CBSA = "CBSA"
    CUSMA = "CUSMA"
    GAC = "GAC"


class VerdictStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    REQUIRES_EXPERT_RULING = "REQUIRES_EXPERT_RULING"


class JobStatus(StrEnum):
    PENDING = "pending"
    LEASED = "leased"
    COMPLETED = "completed"
    FAILED = "failed"


class JobType(StrEnum):
    PACKET_AUDIT = "packet_audit"
    CORPUS_INGEST = "corpus_ingest"
    EVAL_RUN = "eval_run"


class DocumentRole(StrEnum):
    CONTRACT = "contract"
    COMMERCIAL_INVOICE = "commercial_invoice"
    CUSMA_CERTIFICATE = "cusma_certificate"
    TECH_SPEC = "tech_spec"
    BOM_SUMMARY = "bom_summary"
    OTHER = "other"


class CitationSpan(BaseModel):
    doc_id: str
    authority: Authority | None = None
    section_id: str
    page_start: int | None = None
    verbatim_quote: str
    source_chunk_id: str | None = None
    verified: bool = False


class RuleFinding(BaseModel):
    finding_id: str
    obligation_id: str
    authority: Authority
    rule_title: str
    verdict: VerdictStatus
    severity: Literal["critical", "high", "medium", "low"] = "high"
    rationale: str
    remediation: str | None = None
    citations: list[CitationSpan] = Field(default_factory=list)
    evidence_facts: dict[str, Any] = Field(default_factory=dict)
    downgrade_reason: str | None = None
    source: Literal["deterministic", "llm_verified", "hybrid"] = "deterministic"


class StageLatenciesMs(BaseModel):
    parse_ms: float = 0.0
    extract_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    generate_ms: float = 0.0
    verify_ms: float = 0.0
    total_ms: float = 0.0


class AuditReport(BaseModel):
    report_id: str
    session_id: str
    corpus_snapshot_id: str
    playbook_version: str
    retrieval_profile: RetrievalProfile
    llm_model: str
    overall_verdict: VerdictStatus
    findings: list[RuleFinding]
    latencies: StageLatenciesMs
    disclaimer: str
    created_at: datetime
