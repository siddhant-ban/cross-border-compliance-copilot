"""Session-scoped bounded (<= 3 tool steps) Q&A engine with verbatim citation verification."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.audit.auditor import load_gep45_countries_for_snapshot
from compliance_copilot.audit.deterministic_rules import (
    check_cbsa_valuation_alignment,
    check_cusma_annex_5a,
    check_gac_export_controls,
    evaluate_cusma_rvc,
)
from compliance_copilot.audit.extractor import PacketExtractor
from compliance_copilot.audit.schemas import (
    CitationClaim,
    DeterministicCheckResult,
    ExtractedDealPacket,
    TransactionProfile,
)
from compliance_copilot.audit.verifier import CitationVerifier
from compliance_copilot.config import UPL_DISCLAIMER_TEXT
from compliance_copilot.db.models import (
    AuditFindingRow,
    AuditReportRow,
    AuditSessionRow,
    QaTurnRow,
    SessionDocumentRow,
)
from compliance_copilot.domain.models import (
    Authority,
    CitationSpan,
    DocumentRole,
    RetrievalProfile,
)
from compliance_copilot.ingestion.parser import DoclingParser
from compliance_copilot.ports.llm import LlmPort
from compliance_copilot.ports.object_store import ObjectStore
from compliance_copilot.retrieval.retriever import HybridRetriever, RetrievalBundle


class QaToolStep(BaseModel):
    step_number: int
    tool_name: str
    summary: str


class QaAnswer(BaseModel):
    turn_id: str
    session_id: str
    question: str
    answer: str
    citations: list[CitationSpan] = Field(default_factory=list)
    tool_steps: list[QaToolStep] = Field(default_factory=list)
    retrieval_profile: RetrievalProfile
    llm_model: str
    disclaimer: str = UPL_DISCLAIMER_TEXT
    created_at: datetime


class _CandidateQaResponse(BaseModel):
    answer: str
    citations: list[CitationClaim] = Field(default_factory=list)


def _needs_deterministic_helper(question: str) -> bool:
    q = question.casefold()
    keywords = (
        "rvc",
        "regional value",
        "de minimis",
        "cusma",
        "aceum",
        "annex 5-a",
        "gep-45",
        "gep45",
        "encryption",
        "cryptograph",
        "chiffrement",
        "royalt",
        "redevance",
        "assist",
        "apport",
        "valuation",
        "ci1",
        "threshold",
        "seuil",
    )
    return any(kw in q for kw in keywords)


def _format_clauses(bundle: RetrievalBundle) -> str:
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


class ScopedQaEngine:
    """Bounded session-scoped Q&A engine enforcing <= 3 tool steps and verified citations."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        object_store: ObjectStore,
        retriever: HybridRetriever,
        llm_port: LlmPort,
        extractor: PacketExtractor | None = None,
        parser: DoclingParser | None = None,
        verifier: CitationVerifier | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._object_store = object_store
        self._retriever = retriever
        self._llm_port = llm_port
        self._extractor = extractor or PacketExtractor()
        self._parser = parser or DoclingParser()
        self._verifier = verifier or CitationVerifier()

    async def _load_session_context(
        self,
        session_id: str,
    ) -> tuple[ExtractedDealPacket, list[dict[str, Any]]]:
        async with self._session_factory() as session:
            session_row = await session.get(AuditSessionRow, session_id)
            if session_row is None:
                raise ValueError(f"Audit session {session_id!r} not found.")
            tx = TransactionProfile.model_validate(session_row.transaction_profile_json)

            latest_report = await session.scalar(
                select(AuditReportRow)
                .where(AuditReportRow.session_id == session_id)
                .order_by(AuditReportRow.created_at.desc())
                .limit(1)
            )
            doc_rows = list(
                (
                    await session.scalars(
                        select(SessionDocumentRow)
                        .where(SessionDocumentRow.session_id == session_id)
                        .order_by(SessionDocumentRow.created_at.asc())
                    )
                ).all()
            )
            finding_summaries: list[dict[str, Any]] = []
            if latest_report is not None:
                finding_rows = list(
                    (
                        await session.scalars(
                            select(AuditFindingRow).where(
                                AuditFindingRow.report_id == latest_report.id
                            )
                        )
                    ).all()
                )
                for f in finding_rows:
                    finding_summaries.append(
                        {
                            "obligation_id": f.obligation_id,
                            "verdict": f.verdict,
                            "rationale": f.rationale,
                        }
                    )

        if latest_report is not None and latest_report.extracted_packet_json:
            packet = ExtractedDealPacket.model_validate(latest_report.extracted_packet_json)
            return packet, finding_summaries

        documents: list[tuple[DocumentRole, str]] = []
        for doc_row in doc_rows:
            role = DocumentRole(doc_row.document_role)
            if doc_row.parsed_markdown:
                documents.append((role, doc_row.parsed_markdown))
                continue
            raw_bytes = await self._object_store.get_bytes(doc_row.object_key)
            suffix = Path(doc_row.filename).suffix.lower()
            if suffix in {".md", ".txt", ".json", ".yaml", ".yml", ""}:
                md = raw_bytes.decode("utf-8", errors="replace")
            else:
                pdoc = self._parser.parse_bytes(
                    doc_id=doc_row.id,
                    authority=Authority.CBSA,
                    filename=doc_row.filename,
                    raw=raw_bytes,
                )
                md = "\n\n".join(sec.markdown for sec in pdoc.sections)
            documents.append((role, md))

        packet = self._extractor.extract(session_id=session_id, documents=documents, tx=tx)
        return packet, finding_summaries

    async def ask(
        self,
        session_id: str,
        question: str,
        corpus_snapshot_id: str,
        profile: RetrievalProfile,
    ) -> QaAnswer:
        """Answer a session-scoped compliance question in <= 3 bounded tool steps."""
        tool_steps: list[QaToolStep] = []

        # Step 1: Load session facts and any existing audit findings
        packet, finding_summaries = await self._load_session_context(session_id)
        tool_steps.append(
            QaToolStep(
                step_number=1,
                tool_name="load_session_facts",
                summary=(
                    f"Loaded {packet.transaction.direction} {packet.transaction.product_kind} "
                    f"packet ({len(finding_summaries)} prior findings)."
                ),
            )
        )

        # Step 2: Hybrid retrieval against the pinned corpus snapshot
        bundle = await self._retriever.retrieve(
            query=question,
            corpus_snapshot_id=corpus_snapshot_id,
            top_k=6,
        )
        tool_steps.append(
            QaToolStep(
                step_number=2,
                tool_name="hybrid_retrieve",
                summary=f"Retrieved {len(bundle.clauses)} clauses from {corpus_snapshot_id}.",
            )
        )

        # Step 3 (conditional, bounded <= 3 total): Run deterministic trade helper if relevant
        det_results: list[DeterministicCheckResult] = []
        if _needs_deterministic_helper(question):
            if packet.transaction.direction == "import":
                det_results.extend(check_cbsa_valuation_alignment(packet.contract, packet.invoice))
            if packet.transaction.cusma_claimed or packet.bom is not None:
                det_results.extend(
                    check_cusma_annex_5a(packet.cusma_certificate, packet.transaction.cusma_claimed)
                )
                det_results.extend(evaluate_cusma_rvc(packet.bom))
            if packet.transaction.direction == "export":
                gep45_countries = await load_gep45_countries_for_snapshot(
                    self._session_factory, corpus_snapshot_id
                )
                det_results.extend(
                    check_gac_export_controls(
                        packet.transaction,
                        packet.tech_spec,
                        eligible_gep45_countries=gep45_countries,
                    )
                )
            tool_steps.append(
                QaToolStep(
                    step_number=3,
                    tool_name="deterministic_trade_check",
                    summary=f"Evaluated {len(det_results)} deterministic compliance check(s).",
                )
            )

        det_summary = (
            "\n".join(
                f"- {r.rule_id} ({r.verdict.value}): {r.rationale} | facts={r.evidence_facts}"
                for r in det_results
            )
            if det_results
            else "(No deterministic helper executed.)"
        )
        findings_text = (
            "\n".join(
                f"- {f['obligation_id']} ({f['verdict']}): {f['rationale']}"
                for f in finding_summaries
            )
            if finding_summaries
            else "(No prior audit report persisted.)"
        )

        system_prompt = (
            "You are a sovereign Canadian cross-border trade compliance assistant. "
            "Answer the user's question strictly from the session deal-packet facts, "
            "deterministic calculator outputs, and retrieved regulatory clauses. "
            "Include verbatim quotes copied exactly from the retrieved clauses."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"### Deal Packet Summary\n"
            f"{packet.model_dump_json(indent=2, exclude={'raw_sections_by_doc'})}\n\n"
            f"### Prior Findings\n{findings_text}\n\n"
            f"### Deterministic Trade Check Output\n{det_summary}\n\n"
            f"### Retrieved Regulatory Clauses\n{_format_clauses(bundle)}"
        )

        llm_res = await self._llm_port.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=_CandidateQaResponse,
            temperature=0.0,
        )
        verified_citations = self._verifier.verify_qa_citations(llm_res.parsed.citations, bundle)

        now = datetime.now(UTC)
        turn_id = str(uuid.uuid4())
        answer_obj = QaAnswer(
            turn_id=turn_id,
            session_id=session_id,
            question=question,
            answer=llm_res.parsed.answer,
            citations=verified_citations,
            tool_steps=tool_steps,
            retrieval_profile=profile,
            llm_model=self._llm_port.model_id,
            disclaimer=UPL_DISCLAIMER_TEXT,
            created_at=now,
        )

        async with self._session_factory() as session, session.begin():
            session.add(
                QaTurnRow(
                    id=turn_id,
                    session_id=session_id,
                    question=question,
                    answer=answer_obj.answer,
                    citations_json=[c.model_dump(mode="json") for c in verified_citations],
                    tool_steps_json=[s.model_dump(mode="json") for s in tool_steps],
                    retrieval_profile=profile.value,
                    llm_model=self._llm_port.model_id,
                    created_at=now,
                )
            )

        return answer_obj
