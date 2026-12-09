"""Deterministic verbatim citation verifier enforcing Zero False-Clearance (RF-4)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Literal

from compliance_copilot.audit.schemas import (
    CandidateFinding,
    CitationClaim,
    VerifiedFinding,
)
from compliance_copilot.domain.models import CitationSpan, VerdictStatus
from compliance_copilot.retrieval.retriever import RetrievalBundle, RetrievedClause

_WHITESPACE_RE = re.compile(r"\s+")
_MARKDOWN_INLINE_RE = re.compile(r"[*`]+")
_HEADER_LINE_RE = re.compile(r"^\[(?:CBSA|CUSMA|GAC)\s*\|[^\]]*\]$")


def normalize_text(s: str) -> str:
    """Normalize text with NFKC, casefold, stripped Markdown markers, and collapsed whitespace."""
    nfkc = unicodedata.normalize("NFKC", s)
    folded = nfkc.casefold()
    stripped_md = _MARKDOWN_INLINE_RE.sub("", folded)
    return _WHITESPACE_RE.sub(" ", stripped_md).strip()


def _extract_clause_excerpt(clause: RetrievedClause, min_quote_len: int = 20) -> str:
    """Extract a clean verbatim excerpt from a RetrievedClause for deterministic grounding."""
    for source in (clause.parent_text, clause.text):
        lines = [
            line.strip()
            for line in source.splitlines()
            if line.strip() and not _HEADER_LINE_RE.match(line.strip())
        ]
        for line in lines:
            if len(normalize_text(line)) >= min_quote_len:
                return line[:280]
        joined = " ".join(lines).strip()
        if len(normalize_text(joined)) >= min_quote_len:
            return joined[:280]
    fallback = clause.parent_text.strip() or clause.text.strip()
    return fallback[:280]


class CitationVerifier:
    """Validates verbatim regulatory citations against the current RetrievalBundle."""

    def verify_claim(
        self,
        claim: CitationClaim,
        retrieved: RetrievalBundle,
        min_quote_len: int = 20,
    ) -> CitationSpan | None:
        """Return a verified CitationSpan if claim matches a retrieved clause verbatim."""
        norm_quote = normalize_text(claim.verbatim_quote)
        if len(norm_quote) < min_quote_len:
            return None

        claim_sec = claim.section_id.strip()
        if not claim_sec:
            return None

        # Prefer exact doc_id + section_id match, then fallback to section_id match
        matching_clauses = [
            c
            for c in retrieved.clauses
            if c.section_id == claim_sec and (not claim.doc_id or c.doc_id == claim.doc_id)
        ]
        if not matching_clauses:
            matching_clauses = [c for c in retrieved.clauses if c.section_id == claim_sec]

        for clause in matching_clauses:
            norm_text = normalize_text(clause.text)
            norm_parent = normalize_text(clause.parent_text)
            if norm_quote in norm_text or norm_quote in norm_parent:
                return CitationSpan(
                    doc_id=clause.doc_id,
                    authority=clause.authority,
                    section_id=clause.section_id,
                    page_start=clause.page_start,
                    verbatim_quote=claim.verbatim_quote.strip(),
                    source_chunk_id=clause.chunk_id,
                    verified=True,
                )

        return None

    def attach_deterministic_citations(
        self,
        retrieved: RetrievalBundle,
        target_section_ids: Sequence[str] = (),
        max_citations: int = 3,
        min_quote_len: int = 20,
    ) -> list[CitationSpan]:
        """Attach verified CitationSpans from retrieved clauses for deterministic checks."""
        targets = set(target_section_ids)
        selected: list[RetrievedClause] = []

        if targets:
            for clause in retrieved.clauses:
                if clause.section_id in targets or clause.doc_id in targets:
                    selected.append(clause)

        if not selected:
            selected = list(retrieved.clauses[:max_citations])

        spans: list[CitationSpan] = []
        seen_keys: set[tuple[str, str]] = set()
        for clause in selected:
            key = (clause.doc_id, clause.section_id)
            if key in seen_keys:
                continue
            excerpt = _extract_clause_excerpt(clause, min_quote_len=min_quote_len)
            if not excerpt:
                continue
            seen_keys.add(key)
            spans.append(
                CitationSpan(
                    doc_id=clause.doc_id,
                    authority=clause.authority,
                    section_id=clause.section_id,
                    page_start=clause.page_start,
                    verbatim_quote=excerpt,
                    source_chunk_id=clause.chunk_id,
                    verified=True,
                )
            )
            if len(spans) >= max_citations:
                break

        return spans

    def verify_finding(
        self,
        finding: CandidateFinding,
        retrieved: RetrievalBundle,
        min_quote_len: int = 20,
        source: Literal["deterministic", "llm_verified", "hybrid"] = "llm_verified",
    ) -> VerifiedFinding:
        """Verify citations; downgrade unverified LLM PASS/FAIL to INSUFFICIENT_EVIDENCE."""
        verified_spans: list[CitationSpan] = []
        seen: set[tuple[str, str, str]] = set()

        for claim in finding.citations:
            span = self.verify_claim(claim, retrieved, min_quote_len=min_quote_len)
            if span is None:
                continue
            dedup_key = (span.doc_id, span.section_id, normalize_text(span.verbatim_quote))
            if dedup_key not in seen:
                seen.add(dedup_key)
                verified_spans.append(span)

        if source == "deterministic":
            if not verified_spans and retrieved.clauses:
                verified_spans = self.attach_deterministic_citations(
                    retrieved,
                    min_quote_len=min_quote_len,
                )
            return VerifiedFinding(
                obligation_id=finding.obligation_id,
                authority=finding.authority,
                rule_title=finding.rule_title,
                verdict=finding.verdict,
                severity=finding.severity,
                rationale=finding.rationale,
                remediation=finding.remediation,
                citations=verified_spans,
                downgrade_reason=None,
            )

        verdict = finding.verdict
        downgrade_reason: str | None = None
        if not verified_spans and verdict in (VerdictStatus.PASS, VerdictStatus.FAIL):
            verdict = VerdictStatus.INSUFFICIENT_EVIDENCE
            downgrade_reason = "unverified_citation"

        return VerifiedFinding(
            obligation_id=finding.obligation_id,
            authority=finding.authority,
            rule_title=finding.rule_title,
            verdict=verdict,
            severity=finding.severity,
            rationale=finding.rationale,
            remediation=finding.remediation,
            citations=verified_spans,
            downgrade_reason=downgrade_reason,
        )

    def verify_qa_citations(
        self,
        claims: Sequence[CitationClaim],
        retrieved: RetrievalBundle,
        min_quote_len: int = 20,
    ) -> list[CitationSpan]:
        """Verify Q&A citation claims against retrieved clauses, returning only verified spans."""
        verified: list[CitationSpan] = []
        seen: set[tuple[str, str, str]] = set()
        for claim in claims:
            span = self.verify_claim(claim, retrieved, min_quote_len=min_quote_len)
            if span is None:
                continue
            dedup_key = (span.doc_id, span.section_id, normalize_text(span.verbatim_quote))
            if dedup_key not in seen:
                seen.add(dedup_key)
                verified.append(span)
        return verified
