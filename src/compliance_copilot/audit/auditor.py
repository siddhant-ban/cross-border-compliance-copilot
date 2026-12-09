"""Isolated Deal-Packet Auditor orchestrating parse, extract, retrieve, rules, and persistence."""

from __future__ import annotations

import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.audit.deterministic_rules import (
    DEFAULT_GEP45_COUNTRIES,
    check_cbsa_valuation_alignment,
    check_cusma_annex_5a,
    check_gac_export_controls,
    evaluate_cusma_rvc,
)
from compliance_copilot.audit.extractor import PacketExtractor
from compliance_copilot.audit.playbooks import PlaybookRegistry
from compliance_copilot.audit.schemas import (
    CandidateFinding,
    DeterministicCheckResult,
    ExtractedDealPacket,
    PlaybookObligation,
    TransactionProfile,
)
from compliance_copilot.audit.verifier import CitationVerifier
from compliance_copilot.config import UPL_DISCLAIMER_TEXT
from compliance_copilot.db.jobs import StaleLeaseError
from compliance_copilot.db.models import (
    AuditFindingRow,
    AuditReportRow,
    AuditSessionRow,
    JobRow,
    ParentSectionRow,
    SessionDocumentRow,
)
from compliance_copilot.domain.models import (
    AuditReport,
    Authority,
    CitationSpan,
    DocumentRole,
    JobStatus,
    RetrievalProfile,
    RuleFinding,
    StageLatenciesMs,
    VerdictStatus,
)
from compliance_copilot.ingestion.parser import DoclingParser
from compliance_copilot.ports.llm import LlmPort
from compliance_copilot.ports.object_store import ObjectStore
from compliance_copilot.retrieval.retriever import HybridRetriever, RetrievalBundle

_GEP45_HEADER_RE = re.compile(
    r"(?:eligible\s+destination\s+countries(?:\s*\([^)]*\))?|eligible\s+countries)\s*:\s*\**\s*(.*)$",
    re.IGNORECASE,
)
_ISO2_CODE_RE = re.compile(r"\b([A-Z]{2})\b")

_VERDICT_PRIORITY: tuple[VerdictStatus, ...] = (
    VerdictStatus.FAIL,
    VerdictStatus.REQUIRES_EXPERT_RULING,
    VerdictStatus.INSUFFICIENT_EVIDENCE,
    VerdictStatus.PASS,
)


def parse_gep45_countries(markdown_text: str) -> frozenset[str] | None:
    """Parse ISO-2 eligible country codes from a GEP-45-Sec-3 parent section markdown."""
    lines = markdown_text.splitlines()
    for idx, line in enumerate(lines):
        cleaned = re.sub(r"[*_`]+", "", line).strip()
        match = _GEP45_HEADER_RE.search(cleaned)
        if not match:
            continue
        trailing = match.group(1).strip()
        if trailing:
            codes = _ISO2_CODE_RE.findall(trailing)
            if codes:
                return frozenset(codes)
        for lookahead in range(idx + 1, min(len(lines), idx + 6)):
            next_line = re.sub(r"[*_`]+", "", lines[lookahead]).strip()
            if not next_line:
                continue
            if next_line.startswith(("#", "|")):
                break
            codes = _ISO2_CODE_RE.findall(next_line)
            if codes:
                return frozenset(codes)
            break
    return None


async def load_gep45_countries_for_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    corpus_snapshot_id: str,
) -> frozenset[str]:
    """Load GEP-45 eligible ISO-2 countries from parent_sections for the given snapshot."""
    async with session_factory() as session:
        parent_row = await session.scalar(
            select(ParentSectionRow).where(
                ParentSectionRow.corpus_snapshot_id == corpus_snapshot_id,
                ParentSectionRow.doc_id == "GAC-GEP-45",
                ParentSectionRow.section_id == "GEP-45-Sec-3",
            )
        )
    if parent_row is not None:
        parsed = parse_gep45_countries(parent_row.markdown_text)
        if parsed is not None:
            return parsed
    return DEFAULT_GEP45_COUNTRIES


def compute_overall_verdict(findings: list[RuleFinding]) -> VerdictStatus:
    """Compute overall 4-state verdict; empty findings never auto-clear (INSUFFICIENT_EVIDENCE)."""
    if not findings:
        return VerdictStatus.INSUFFICIENT_EVIDENCE
    verdicts = {f.verdict for f in findings}
    for candidate in _VERDICT_PRIORITY:
        if candidate in verdicts:
            return candidate
    return VerdictStatus.INSUFFICIENT_EVIDENCE


def _format_clauses_for_prompt(bundle: RetrievalBundle) -> str:
    if not bundle.clauses:
        return "(No regulatory clauses retrieved.)"
    blocks: list[str] = []
    for clause in bundle.clauses:
        header = (
            f"[{clause.authority.value} | {clause.doc_id} | "
            f"{clause.section_id} | p.{clause.page_start}]"
        )
        body = clause.parent_text.strip() or clause.text.strip()
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


def _summarize_packet(packet: ExtractedDealPacket) -> str:
    return packet.model_dump_json(indent=2, exclude={"raw_sections_by_doc"})


class PacketAuditor:
    """Runs isolated deal-packet audits with zero Qdrant writes and strict citation verification."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        object_store: ObjectStore,
        retriever: HybridRetriever,
        llm_port: LlmPort,
        extractor: PacketExtractor | None = None,
        parser: DoclingParser | None = None,
        playbook_registry: PlaybookRegistry | None = None,
        verifier: CitationVerifier | None = None,
        playbook_version: str = "v1",
    ) -> None:
        self._session_factory = session_factory
        self._object_store = object_store
        self._retriever = retriever
        self._llm_port = llm_port
        self._extractor = extractor or PacketExtractor()
        self._parser = parser or DoclingParser()
        self._playbook_registry = playbook_registry or PlaybookRegistry(version=playbook_version)
        self._verifier = verifier or CitationVerifier()

    async def _parse_session_documents(
        self,
        doc_rows: list[SessionDocumentRow],
    ) -> list[tuple[DocumentRole, str]]:
        parsed_docs: list[tuple[DocumentRole, str]] = []
        updates: dict[str, str] = {}

        for doc_row in doc_rows:
            role = DocumentRole(doc_row.document_role)
            if doc_row.parsed_markdown:
                parsed_docs.append((role, doc_row.parsed_markdown))
                continue

            raw_bytes = await self._object_store.get_bytes(doc_row.object_key)
            suffix = Path(doc_row.filename).suffix.lower()
            if suffix in {".md", ".txt", ".json", ".yaml", ".yml", ""}:
                markdown_text = raw_bytes.decode("utf-8", errors="replace")
            else:
                pdoc = self._parser.parse_bytes(
                    doc_id=doc_row.id,
                    authority=Authority.CBSA,
                    filename=doc_row.filename,
                    raw=raw_bytes,
                    title=doc_row.filename,
                )
                markdown_text = "\n\n".join(
                    f"## {' > '.join(sec.heading_path)}\n{sec.markdown}"
                    if sec.heading_path
                    else sec.markdown
                    for sec in pdoc.sections
                )
            updates[doc_row.id] = markdown_text
            parsed_docs.append((role, markdown_text))

        if updates:
            async with self._session_factory() as session, session.begin():
                for doc_id, md in updates.items():
                    row = await session.get(SessionDocumentRow, doc_id)
                    if row is not None:
                        row.parsed_markdown = md

        return parsed_docs

    def _run_deterministic_checks(
        self,
        packet: ExtractedDealPacket,
        obligations: list[PlaybookObligation],
        gep45_countries: frozenset[str],
    ) -> dict[str, DeterministicCheckResult]:
        selected_ids = {o.obligation_id for o in obligations}
        selected_rule_ids = {
            rid for o in obligations for rid in o.deterministic_rule_ids
        }
        all_target_ids = selected_ids | selected_rule_ids

        results: list[DeterministicCheckResult] = []
        if packet.transaction.direction == "import" or any(
            rid.startswith("CBSA-") for rid in all_target_ids
        ):
            results.extend(check_cbsa_valuation_alignment(packet.contract, packet.invoice))

        if packet.transaction.cusma_claimed or "CUSMA-ANNEX-5A" in all_target_ids:
            results.extend(
                check_cusma_annex_5a(packet.cusma_certificate, packet.transaction.cusma_claimed)
            )

        if "CUSMA-RVC-COMPLIANCE" in all_target_ids:
            results.extend(evaluate_cusma_rvc(packet.bom))

        if packet.transaction.direction == "export" or any(
            rid.startswith("GAC-") for rid in all_target_ids
        ):
            results.extend(
                check_gac_export_controls(
                    packet.transaction,
                    packet.tech_spec,
                    eligible_gep45_countries=gep45_countries,
                )
            )

        return {res.rule_id: res for res in results}

    async def _assert_lease_active(
        self,
        session: AsyncSession,
        job_id: str,
        expected_worker_id: str | None,
        expected_attempts: int | None,
    ) -> None:
        if expected_worker_id is None and expected_attempts is None:
            return
        job_row = await session.scalar(
            select(JobRow).where(JobRow.id == job_id).with_for_update()
        )
        if (
            job_row is None
            or job_row.status != JobStatus.LEASED.value
            or (expected_worker_id is not None and job_row.worker_id != expected_worker_id)
            or (expected_attempts is not None and job_row.attempts != expected_attempts)
        ):
            raise StaleLeaseError(
                f"Lease lost for job {job_id!r} "
                f"(expected worker={expected_worker_id!r}, attempts={expected_attempts!r})."
            )

    async def run_audit(
        self,
        session_id: str,
        corpus_snapshot_id: str,
        profile: RetrievalProfile,
        job_id: str | None = None,
        expected_worker_id: str | None = None,
        expected_attempts: int | None = None,
    ) -> AuditReport:
        """Execute an isolated compliance audit for session_id against corpus_snapshot_id."""
        total_start = time.perf_counter()

        async with self._session_factory() as session, session.begin():
            if job_id is not None:
                await self._assert_lease_active(
                    session, job_id, expected_worker_id, expected_attempts
                )
            session_row = await session.get(AuditSessionRow, session_id)
            if session_row is None:
                raise ValueError(f"Audit session {session_id!r} not found.")
            session_row.status = "running"
            session_row.corpus_snapshot_id = corpus_snapshot_id
            session_row.retrieval_profile = profile.value
            session_row.updated_at = datetime.now(UTC)
            tx = TransactionProfile.model_validate(session_row.transaction_profile_json)
            doc_rows = list(
                (
                    await session.scalars(
                        select(SessionDocumentRow)
                        .where(SessionDocumentRow.session_id == session_id)
                        .order_by(SessionDocumentRow.created_at.asc())
                    )
                ).all()
            )

        try:
            # 1. Parse session documents from ObjectStore
            t_parse = time.perf_counter()
            documents = await self._parse_session_documents(doc_rows)
            parse_ms = (time.perf_counter() - t_parse) * 1000.0

            # 2. Extract structured deal packet
            t_extract = time.perf_counter()
            packet = self._extractor.extract(session_id=session_id, documents=documents, tx=tx)
            extract_ms = (time.perf_counter() - t_extract) * 1000.0

            # 3. Load snapshot-scoped GEP-45 country list (v1 -> v2 drift aware)
            gep45_countries = await load_gep45_countries_for_snapshot(
                self._session_factory, corpus_snapshot_id
            )

            # 4. Select playbook obligations & run deterministic calculators
            obligations = self._playbook_registry.select_checks(packet)
            det_by_rule = self._run_deterministic_checks(packet, obligations, gep45_countries)

            # 5. Retrieve regulatory clauses per obligation and adjudicate/attach citations
            retrieve_ms = 0.0
            rerank_ms = 0.0
            generate_ms = 0.0
            verify_ms = 0.0

            findings: list[RuleFinding] = []
            for obligation in obligations:
                bundle = await self._retriever.retrieve(
                    query=obligation.query_hint,
                    corpus_snapshot_id=corpus_snapshot_id,
                    top_k=6,
                    authority_filter=[obligation.authority],
                )
                retrieve_ms += bundle.retrieve_ms
                rerank_ms += bundle.rerank_ms

                det_match: DeterministicCheckResult | None = None
                for rule_id in obligation.deterministic_rule_ids:
                    if rule_id in det_by_rule:
                        det_match = det_by_rule[rule_id]
                        break
                if det_match is None and obligation.obligation_id in det_by_rule:
                    det_match = det_by_rule[obligation.obligation_id]

                if det_match is not None:
                    t_ver = time.perf_counter()
                    citations: list[CitationSpan] = self._verifier.attach_deterministic_citations(
                        retrieved=bundle,
                        target_section_ids=det_match.target_section_ids,
                    )
                    verify_ms += (time.perf_counter() - t_ver) * 1000.0
                    findings.append(
                        RuleFinding(
                            finding_id=str(uuid.uuid4()),
                            obligation_id=obligation.obligation_id,
                            authority=det_match.authority,
                            rule_title=det_match.rule_title,
                            verdict=det_match.verdict,
                            severity=det_match.severity,
                            rationale=det_match.rationale,
                            remediation=det_match.remediation,
                            citations=citations,
                            evidence_facts=det_match.evidence_facts,
                            downgrade_reason=None,
                            source="deterministic",
                        )
                    )
                    continue

                if obligation.requires_llm_adjudication:
                    sys_prompt = (
                        "You are a Canadian cross-border trade compliance auditor. "
                        "Adjudicate ONLY using the provided deal-packet facts and retrieved "
                        "regulatory clauses. Every citation must include a verbatim quote copied "
                        "directly from the retrieved clauses."
                    )
                    user_prompt = (
                        f"obligation_id: {obligation.obligation_id}\n"
                        f"authority: {obligation.authority.value}\n"
                        f"title: {obligation.title}\n\n"
                        f"### Deal Packet Facts\n{_summarize_packet(packet)}\n\n"
                        f"### Retrieved Regulatory Clauses\n{_format_clauses_for_prompt(bundle)}"
                    )
                    t_gen = time.perf_counter()
                    llm_res = await self._llm_port.generate_structured(
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        schema=CandidateFinding,
                        temperature=0.0,
                    )
                    generate_ms += (time.perf_counter() - t_gen) * 1000.0

                    candidate = llm_res.parsed.model_copy(
                        update={
                            "obligation_id": obligation.obligation_id,
                            "authority": obligation.authority,
                            "rule_title": llm_res.parsed.rule_title or obligation.title,
                            "severity": obligation.severity,
                        }
                    )
                    t_ver = time.perf_counter()
                    verified = self._verifier.verify_finding(
                        candidate, bundle, source="llm_verified"
                    )
                    verify_ms += (time.perf_counter() - t_ver) * 1000.0
                    findings.append(
                        RuleFinding(
                            finding_id=str(uuid.uuid4()),
                            obligation_id=verified.obligation_id,
                            authority=verified.authority,
                            rule_title=verified.rule_title,
                            verdict=verified.verdict,
                            severity=verified.severity,
                            rationale=verified.rationale,
                            remediation=verified.remediation,
                            citations=verified.citations,
                            evidence_facts={},
                            downgrade_reason=verified.downgrade_reason,
                            source="llm_verified",
                        )
                    )

            overall_verdict = compute_overall_verdict(findings)
            total_ms = (time.perf_counter() - total_start) * 1000.0
            latencies = StageLatenciesMs(
                parse_ms=parse_ms,
                extract_ms=extract_ms,
                retrieve_ms=retrieve_ms,
                rerank_ms=rerank_ms,
                generate_ms=generate_ms,
                verify_ms=verify_ms,
                total_ms=total_ms,
            )

            now = datetime.now(UTC)
            report_id = str(uuid.uuid4())
            report = AuditReport(
                report_id=report_id,
                session_id=session_id,
                corpus_snapshot_id=corpus_snapshot_id,
                playbook_version=self._playbook_registry.version,
                retrieval_profile=profile,
                llm_model=self._llm_port.model_id,
                overall_verdict=overall_verdict,
                findings=findings,
                latencies=latencies,
                disclaimer=UPL_DISCLAIMER_TEXT,
                created_at=now,
            )

            # RF-5 Idempotent persistence: fence job lease, then replace any prior report.
            async with self._session_factory() as session, session.begin():
                if job_id is not None:
                    await self._assert_lease_active(
                        session, job_id, expected_worker_id, expected_attempts
                    )
                    await session.execute(
                        delete(AuditReportRow).where(AuditReportRow.job_id == job_id)
                    )
                    await session.flush()

                extracted_json: dict[str, Any] = packet.model_dump(mode="json")
                session.add(
                    AuditReportRow(
                        id=report_id,
                        session_id=session_id,
                        job_id=job_id,
                        corpus_snapshot_id=corpus_snapshot_id,
                        playbook_version=self._playbook_registry.version,
                        retrieval_profile=profile.value,
                        llm_model=self._llm_port.model_id,
                        overall_verdict=overall_verdict.value,
                        latencies_json=latencies.model_dump(mode="json"),
                        extracted_packet_json=extracted_json,
                        disclaimer=UPL_DISCLAIMER_TEXT,
                        created_at=now,
                    )
                )
                for finding in findings:
                    session.add(
                        AuditFindingRow(
                            id=finding.finding_id,
                            report_id=report_id,
                            session_id=session_id,
                            obligation_id=finding.obligation_id,
                            authority=finding.authority.value,
                            rule_title=finding.rule_title,
                            verdict=finding.verdict.value,
                            severity=finding.severity,
                            rationale=finding.rationale,
                            remediation=finding.remediation,
                            citations_json=[
                                c.model_dump(mode="json") for c in finding.citations
                            ],
                            evidence_facts_json=finding.evidence_facts,
                            downgrade_reason=finding.downgrade_reason,
                            source=finding.source,
                        )
                    )

                sess_row = await session.get(AuditSessionRow, session_id)
                if sess_row is not None:
                    sess_row.status = "completed"
                    sess_row.updated_at = now

            return report
        except StaleLeaseError:
            raise
        except Exception:
            async with self._session_factory() as session, session.begin():
                lease_active = True
                if (
                    job_id is not None
                    and expected_worker_id is not None
                    and expected_attempts is not None
                ):
                    try:
                        await self._assert_lease_active(
                            session,
                            job_id=job_id,
                            expected_worker_id=expected_worker_id,
                            expected_attempts=expected_attempts,
                        )
                    except StaleLeaseError:
                        lease_active = False
                if lease_active:
                    sess_row = await session.get(AuditSessionRow, session_id)
                    if sess_row is not None and sess_row.status != "completed":
                        sess_row.status = "failed"
                        sess_row.updated_at = datetime.now(UTC)
            raise
