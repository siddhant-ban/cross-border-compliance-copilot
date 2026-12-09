"""Wave 4 TDD Tests (Task 6): Auditor, Extractor, Verifier, Scoped QA, and SessionManager."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.adapters.bge_http_adapter import DeterministicFakeRetrievalAdapter
from compliance_copilot.adapters.s3_object_store import InMemoryObjectStore
from compliance_copilot.adapters.vllm_adapter import (
    DeterministicFallbackLlmAdapter,
    ScriptedLlmAdapter,
)
from compliance_copilot.audit.auditor import PacketAuditor
from compliance_copilot.audit.extractor import PacketExtractor
from compliance_copilot.audit.playbooks import PlaybookRegistry
from compliance_copilot.audit.qa import QaAnswer, ScopedQaEngine
from compliance_copilot.audit.schemas import (
    CandidateFinding,
    CitationClaim,
    ExtractedTechSpec,
    TransactionProfile,
)
from compliance_copilot.audit.session_manager import (
    SessionDetail,
    SessionManager,
    SessionNotFoundError,
)
from compliance_copilot.audit.verifier import CitationVerifier, normalize_text
from compliance_copilot.config import UPL_DISCLAIMER_TEXT, Settings
from compliance_copilot.db.jobs import PostgresJobQueue, StaleLeaseError
from compliance_copilot.db.models import (
    AuditFindingRow,
    AuditReportRow,
    AuditSessionRow,
    JobRow,
    QaTurnRow,
    SessionDocumentRow,
)
from compliance_copilot.domain.models import (
    Authority,
    DocumentRole,
    JobStatus,
    JobType,
    RetrievalProfile,
    SovereignMode,
    VerdictStatus,
)
from compliance_copilot.ingestion import (
    CorpusFetcher,
    CorpusIndexer,
    DoclingParser,
    HierarchicalChunker,
)
from compliance_copilot.retrieval import HybridRetriever, RetrievalBundle, RetrievedClause
from compliance_copilot.worker import ComplianceWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "corpus_manifest.yaml"


async def _seed_corpus(
    db_session_factory: async_sessionmaker[AsyncSession],
    qdrant: AsyncQdrantClient,
    snapshot_id: str = "snap-v1",
    patch_markdown: tuple[str, str, str] | None = None,
) -> tuple[HybridRetriever, DeterministicFakeRetrievalAdapter]:
    settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
    store = InMemoryObjectStore()
    fetcher = CorpusFetcher(settings=settings, object_store=store, seed_root=REPO_ROOT)
    parser = DoclingParser()
    chunker = HierarchicalChunker(max_tokens=384, overlap_tokens=48)
    adapter = DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3)
    indexer = CorpusIndexer(
        fetcher=fetcher,
        parser=parser,
        chunker=chunker,
        qdrant=qdrant,
        session_factory=db_session_factory,
        manifest_path=MANIFEST_PATH,
    )
    await indexer.ingest_snapshot(
        snapshot_label=snapshot_id,
        profiles=[adapter],
        snapshot_id=snapshot_id,
        patch_markdown=patch_markdown,
    )
    retriever = HybridRetriever(
        qdrant=qdrant,
        model_port=adapter,
        session_factory=db_session_factory,
    )
    return retriever, adapter


def _sample_retrieval_bundle() -> RetrievalBundle:
    clause = RetrievedClause(
        chunk_id="chunk-gep45-1",
        doc_id="GAC-GEP-45",
        authority=Authority.GAC,
        section_id="GEP-45-Sec-3",
        heading_path=["GEP-45", "Section 3"],
        page_start=1,
        text=(
            "[GAC | GAC-GEP-45 | GEP-45-Sec-3 | p.1]\n"
            "General Export Permit No. 45 (GEP-45) authorizes the export or transfer of "
            "eligible cryptographic goods and software strictly to commercial or consumer "
            "end-users in the eligible destinations listed below."
        ),
        parent_text=(
            "General Export Permit No. 45 (GEP-45) authorizes the export or transfer of "
            "eligible cryptographic goods and software strictly to commercial or consumer "
            "end-users in the eligible destinations listed below.\n"
            "Eligible Destination Countries (ISO-2 Codes): AT, AU, DE, FR, GB, JP, KR, US."
        ),
        score=0.95,
    )
    return RetrievalBundle(
        query="GEP-45 eligible destinations",
        profile=RetrievalProfile.BGE_M3,
        corpus_snapshot_id="snap-v1",
        clauses=[clause],
        retrieve_ms=1.2,
        rerank_ms=0.8,
    )


class TestPacketExtractor:
    def test_extracts_english_bilingual_and_yaml_frontmatter_packets(self) -> None:
        extractor = PacketExtractor()
        tx = TransactionProfile(
            direction="import",
            product_kind="hybrid",
            origin_country="US",
            destination_country="CA",
            cusma_claimed=True,
            language="en",
        )
        contract_md = (
            "---\n"
            "incoterm: DDP\n"
            "governing_law: Ontario\n"
            "---\n"
            "# Supply Agreement\n"
            "Mandatory Software Royalty: CAD 12,500.00\n"
            "Buyer Assists Value: $3,200.00 CAD\n"
            "Buyer shall pay the mandatory software royalty as a condition of sale.\n"
        )
        invoice_md = (
            "# Canada Customs Invoice (CI1)\n"
            "Exporter Name: Acme US Photonics Inc.\n"
            "Importer Name: Maple Leaf Networks Ltd.\n"
            "Description of Goods: Optical Cryptographic Switch\n"
            "HS Tariff Code: 8517.62.00\n"
            "Country of Origin: US\n"
            "Declared Value (CAD): 85,000.00\n"
            "Includes Software Royalty: No\n"
            "Includes Assists: Yes\n"
        )
        cusma_md = (
            "# CUSMA Certification of Origin\n"
            "Certifier Role: exporter\n"
            "Certifier Name: Alice Tremblay\n"
            "Certifier Title: Director of Trade Compliance\n"
            "Exporter Name: Acme US Photonics Inc.\n"
            "Producer Name: Acme US Photonics Inc.\n"
            "Importer Name: Maple Leaf Networks Ltd.\n"
            "HS Classification: 8517.62\n"
            "Origin Criterion: B\n"
            "Blanket Period: 2026-01-01 to 2026-12-31\n"
            "Authorized Signature Date: 2026-01-15\n"
        )
        bom_md = (
            "# BOM Summary\n"
            "Transaction Value: 85,000.00 CAD\n"
            "Net Cost: 70,000.00 CAD\n"
            "Non-Originating Value: 25,000.00 CAD\n"
            "HS Tariff Change Satisfied: Yes\n"
        )
        packet = extractor.extract(
            session_id="sess-en",
            documents=[
                (DocumentRole.CONTRACT, contract_md),
                (DocumentRole.COMMERCIAL_INVOICE, invoice_md),
                (DocumentRole.CUSMA_CERTIFICATE, cusma_md),
                (DocumentRole.BOM_SUMMARY, bom_md),
            ],
            tx=tx,
        )

        assert packet.session_id == "sess-en"
        assert packet.contract is not None
        assert packet.contract.royalty_required is True
        assert packet.contract.mandatory_software_royalty_cad == pytest.approx(12500.0)
        assert packet.contract.assist_value_cad == pytest.approx(3200.0)
        assert packet.contract.incoterm == "DDP"
        assert packet.contract.governing_law == "Ontario"
        assert packet.contract.evidence_quotes

        assert packet.invoice is not None
        assert packet.invoice.declared_value_cad == pytest.approx(85000.0)
        assert packet.invoice.includes_software_royalty is False
        assert packet.invoice.includes_assists is True
        assert packet.invoice.hs_tariff_code == "8517.62.00"
        assert packet.invoice.country_of_origin == "US"

        assert packet.cusma_certificate is not None
        assert packet.cusma_certificate.certifier_role == "exporter"
        assert packet.cusma_certificate.certifier_title == "Director of Trade Compliance"
        assert packet.cusma_certificate.origin_criterion == "B"
        assert packet.cusma_certificate.authorized_signature_date == "2026-01-15"

        assert packet.bom is not None
        assert packet.bom.transaction_value_cad == pytest.approx(85000.0)
        assert packet.bom.non_originating_value_cad == pytest.approx(25000.0)
        assert packet.bom.hs_tariff_change_satisfied is True

    def test_extracts_french_documents_and_rf3_ambiguous_encryption(self) -> None:
        extractor = PacketExtractor()
        tx = TransactionProfile(
            direction="export",
            product_kind="software",
            origin_country="CA",
            destination_country="DE",
            language="fr",
        )
        fr_contract = (
            "# Contrat de licence logicielle\n"
            "Redevance logicielle obligatoire : 12 500,00 CAD\n"
            "Valeur des apports : 1 500,00 CAD\n"
            "Droit applicable : Québec\n"
        )
        fr_invoice = (
            "# Facture commerciale\n"
            "Exportateur : Logiciels Boréal Inc.\n"
            "Importateur : Deutsche Tech GmbH\n"
            "Description des marchandises : Suite logicielle de sécurité\n"
            "Code SH : 8523.49.00\n"
            "Pays d'origine : CA\n"
            "Valeur déclarée : 40 000,00 CAD\n"
            "Inclut redevance logicielle : Non\n"
        )
        fr_cusma = (
            "# Certificat d'origine ACEUM\n"
            "Qualité du certificateur : exportateur\n"
            "Nom du certificateur : Marc Gagnon\n"
            "Titre du certificateur : Directeur conformité\n"
            "Exportateur : Logiciels Boréal Inc.\n"
            "Producteur : Logiciels Boréal Inc.\n"
            "Importateur : Deutsche Tech GmbH\n"
            "Classement SH : 8523.49\n"
            "Critère d'origine : A\n"
            "Date de signature autorisée : 2026-02-10\n"
        )
        # Ambiguous AES encryption spec (no bit length, no mass-market status) -> RF-3!
        fr_tech_ambiguous = (
            "# Spécification technique\n"
            "Le produit utilise le chiffrement AES encryption pour protéger les données.\n"
            "Utilisateur final : commercial\n"
        )
        packet = extractor.extract(
            session_id="sess-fr",
            documents=[
                (DocumentRole.CONTRACT, fr_contract),
                (DocumentRole.COMMERCIAL_INVOICE, fr_invoice),
                (DocumentRole.CUSMA_CERTIFICATE, fr_cusma),
                (DocumentRole.TECH_SPEC, fr_tech_ambiguous),
            ],
            tx=tx,
        )

        assert packet.contract is not None
        assert packet.contract.mandatory_software_royalty_cad == pytest.approx(12500.0)
        assert packet.contract.assist_value_cad == pytest.approx(1500.0)
        assert packet.invoice is not None
        assert packet.invoice.declared_value_cad == pytest.approx(40000.0)
        assert packet.invoice.includes_software_royalty is False
        assert packet.cusma_certificate is not None
        assert packet.cusma_certificate.certifier_role == "exporter"
        assert packet.cusma_certificate.origin_criterion == "A"
        assert packet.tech_spec is not None
        assert packet.tech_spec.uses_encryption is True
        assert packet.tech_spec.symmetric_key_bits is None
        assert packet.tech_spec.is_mass_market_retail is None

        # Explicit French encryption keys
        fr_tech_explicit = (
            "# Spécification technique\n"
            "Utilise le chiffrement : Oui\n"
            "Longueur de clé : 256 bits\n"
            "Grand public : Non\n"
        )
        explicit_pkt = extractor.extract(
            session_id="sess-fr-2",
            documents=[(DocumentRole.TECH_SPEC, fr_tech_explicit)],
            tx=tx,
        )
        assert explicit_pkt.tech_spec is not None
        assert explicit_pkt.tech_spec.uses_encryption is True
        assert explicit_pkt.tech_spec.symmetric_key_bits == 256
        assert explicit_pkt.tech_spec.is_mass_market_retail is False

    async def test_optional_llm_fallback_fills_unstructured_tech_spec(self) -> None:
        scripted = ScriptedLlmAdapter(
            responses=[
                ExtractedTechSpec(
                    uses_encryption=True,
                    symmetric_key_bits=256,
                    is_mass_market_retail=True,
                    encryption_description="AES-256 mass market",
                )
            ]
        )
        extractor = PacketExtractor(llm_port=scripted)
        tx = TransactionProfile(
            direction="export", product_kind="software", destination_country="DE"
        )
        unstructured = "Product documentation mentions AES encryption module."
        packet = await extractor.aextract(
            session_id="sess-llm-extract",
            documents=[(DocumentRole.TECH_SPEC, unstructured)],
            tx=tx,
        )
        assert packet.tech_spec is not None
        assert packet.tech_spec.symmetric_key_bits == 256
        assert packet.tech_spec.is_mass_market_retail is True
        assert len(scripted.calls) == 1


class TestCitationVerifierRF4:
    def test_normalize_text_nfkc_casefold_whitespace(self) -> None:
        raw = "  Éligible\u00a0Destination   Countries\n\t(ISO-2)  "
        assert normalize_text(raw) == "éligible destination countries (iso-2)"

    def test_verifies_verbatim_quote_with_whitespace_case_normalization(self) -> None:
        verifier = CitationVerifier()
        bundle = _sample_retrieval_bundle()
        cand = CandidateFinding(
            obligation_id="GAC-CRYPTO-THRESHOLD",
            authority=Authority.GAC,
            rule_title="GEP-45 Check",
            verdict=VerdictStatus.PASS,
            rationale="Eligible under GEP-45.",
            citations=[
                CitationClaim(
                    doc_id="GAC-GEP-45",
                    section_id="GEP-45-Sec-3",
                    verbatim_quote=(
                        "  AUTHORIZES THE EXPORT OR TRANSFER OF ELIGIBLE CRYPTOGRAPHIC GOODS "
                        "AND SOFTWARE  "
                    ),
                )
            ],
        )
        verified = verifier.verify_finding(cand, bundle)
        assert verified.verdict == VerdictStatus.PASS
        assert verified.downgrade_reason is None
        assert len(verified.citations) == 1
        assert verified.citations[0].verified is True
        assert verified.citations[0].source_chunk_id == "chunk-gep45-1"

    def test_hallucinated_section_id_downgrades_pass_to_insufficient_evidence(self) -> None:
        verifier = CitationVerifier()
        bundle = _sample_retrieval_bundle()
        cand = CandidateFinding(
            obligation_id="GAC-CRYPTO-THRESHOLD",
            authority=Authority.GAC,
            rule_title="GEP-45 Check",
            verdict=VerdictStatus.PASS,
            rationale="Cleared by fake section.",
            citations=[
                CitationClaim(
                    doc_id="GAC-GEP-45",
                    section_id="Section-99-Fake",
                    verbatim_quote=(
                        "authorizes the export or transfer of eligible cryptographic goods"
                    ),
                )
            ],
        )
        verified = verifier.verify_finding(cand, bundle)
        assert verified.verdict == VerdictStatus.INSUFFICIENT_EVIDENCE
        assert verified.downgrade_reason == "unverified_citation"
        assert verified.citations == []

    def test_paraphrased_or_short_quote_downgrades_pass_and_fail(self) -> None:
        verifier = CitationVerifier()
        bundle = _sample_retrieval_bundle()
        paraphrased = CandidateFinding(
            obligation_id="GAC-CRYPTO-THRESHOLD",
            authority=Authority.GAC,
            rule_title="GEP-45 Check",
            verdict=VerdictStatus.PASS,
            rationale="Paraphrased regulatory rule.",
            citations=[
                CitationClaim(
                    doc_id="GAC-GEP-45",
                    section_id="GEP-45-Sec-3",
                    verbatim_quote=(
                        "GEP-45 lets commercial firms ship crypto goods freely to allies."
                    ),
                ),
                CitationClaim(
                    doc_id="GAC-GEP-45",
                    section_id="GEP-45-Sec-3",
                    verbatim_quote="eligible goods",  # < 20 chars
                ),
            ],
        )
        verified_pass = verifier.verify_finding(paraphrased, bundle)
        assert verified_pass.verdict == VerdictStatus.INSUFFICIENT_EVIDENCE
        assert verified_pass.downgrade_reason == "unverified_citation"
        assert verified_pass.citations == []

        fail_unverified = paraphrased.model_copy(update={"verdict": VerdictStatus.FAIL})
        verified_fail = verifier.verify_finding(fail_unverified, bundle)
        assert verified_fail.verdict == VerdictStatus.INSUFFICIENT_EVIDENCE
        assert verified_fail.downgrade_reason == "unverified_citation"
        assert verified_fail.citations == []

    def test_strips_unverified_claims_on_all_verdicts_and_preserves_deterministic(self) -> None:
        verifier = CitationVerifier()
        bundle = _sample_retrieval_bundle()

        expert_cand = CandidateFinding(
            obligation_id="GAC-CUSTOM",
            authority=Authority.GAC,
            rule_title="Custom Crypto",
            verdict=VerdictStatus.REQUIRES_EXPERT_RULING,
            rationale="Needs GAC assessment.",
            citations=[
                CitationClaim(
                    doc_id="GAC-GEP-45",
                    section_id="Section-99-Fake",
                    verbatim_quote="This quote does not exist anywhere in the bundle.",
                )
            ],
        )
        verified_expert = verifier.verify_finding(expert_cand, bundle)
        assert verified_expert.verdict == VerdictStatus.REQUIRES_EXPERT_RULING
        assert verified_expert.citations == []
        assert verified_expert.downgrade_reason is None

        # Deterministic source is never downgraded even if LLM citations aren't present
        det_cand = CandidateFinding(
            obligation_id="GAC-CRYPTO-THRESHOLD",
            authority=Authority.GAC,
            rule_title="Deterministic Crypto Check",
            verdict=VerdictStatus.PASS,
            rationale="Deterministic pass.",
            citations=[],
        )
        verified_det = verifier.verify_finding(det_cand, bundle, source="deterministic")
        assert verified_det.verdict == VerdictStatus.PASS
        assert verified_det.downgrade_reason is None
        assert len(verified_det.citations) >= 1
        assert verified_det.citations[0].verified is True

        # QA citation verification
        qa_spans = verifier.verify_qa_citations(
            [
                CitationClaim(
                    doc_id="GAC-GEP-45",
                    section_id="GEP-45-Sec-3",
                    verbatim_quote="strictly to commercial or consumer end-users in the eligible",
                ),
                CitationClaim(
                    doc_id="GAC-GEP-45",
                    section_id="Section-99-Fake",
                    verbatim_quote="hallucinated fake section quote",
                ),
            ],
            bundle,
        )
        assert len(qa_spans) == 1
        assert qa_spans[0].verified is True

    def test_markdown_emphasis_and_code_markers_normalized_without_false_downgrade(
        self,
    ) -> None:
        verifier = CitationVerifier()
        clause = RetrievedClause(
            chunk_id="chunk-md-1",
            doc_id="GAC-GEP-45",
            authority=Authority.GAC,
            section_id="GEP-45-Sec-3",
            heading_path=["GEP-45", "Section 3"],
            page_start=1,
            text=(
                "[GAC | GAC-GEP-45 | GEP-45-Sec-3 | p.1]\n"
                "**General Export Permit No. 45** authorizes the export of "
                "`eligible cryptographic goods` to listed allied destinations."
            ),
            parent_text=(
                "**General Export Permit No. 45** authorizes the export of "
                "`eligible cryptographic goods` to listed allied destinations."
            ),
            score=0.95,
        )
        bundle = RetrievalBundle(
            query="GEP-45 markdown emphasis",
            profile=RetrievalProfile.BGE_M3,
            corpus_snapshot_id="snap-v1",
            clauses=[clause],
            retrieve_ms=1.0,
            rerank_ms=0.5,
        )
        cand = CandidateFinding(
            obligation_id="GAC-CRYPTO-THRESHOLD",
            authority=Authority.GAC,
            rule_title="GEP-45 Check",
            verdict=VerdictStatus.PASS,
            rationale="Cleared under GEP-45.",
            citations=[
                CitationClaim(
                    doc_id="GAC-GEP-45",
                    section_id="GEP-45-Sec-3",
                    verbatim_quote=(
                        "General Export Permit No. 45 authorizes the export of "
                        "eligible cryptographic goods to listed allied destinations."
                    ),
                )
            ],
        )
        verified = verifier.verify_finding(cand, bundle)
        assert verified.verdict == VerdictStatus.PASS
        assert verified.downgrade_reason is None
        assert len(verified.citations) == 1
        assert verified.citations[0].verified is True


class TestSessionManagerAndRF2Isolation:
    async def test_session_lifecycle_and_complete_purge_rf2(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        store = InMemoryObjectStore()
        mgr = SessionManager(session_factory=db_session_factory, object_store=store)

        tx = TransactionProfile(direction="import", product_kind="hybrid", cusma_claimed=False)
        sess_1 = await mgr.create_session(transaction=tx, title="Packet A")
        sess_2 = await mgr.create_session(transaction=tx, title="Packet B")

        doc_1 = await mgr.upload_document(
            session_id=sess_1,
            filename="contract.md",
            raw_bytes=b"Mandatory Software Royalty: CAD 5000",
            document_role=DocumentRole.CONTRACT,
            content_type="text/markdown",
        )
        doc_2 = await mgr.upload_document(
            session_id=sess_2,
            filename="other.md",
            raw_bytes=b"Keep me",
            document_role=DocumentRole.OTHER,
        )
        assert doc_1.object_key == f"sessions/{sess_1}/{doc_1.id}/contract.md"
        assert await store.exists(doc_1.object_key) is True
        assert await store.exists(doc_2.object_key) is True

        detail = await mgr.get_session_detail(sess_1)
        assert isinstance(detail, SessionDetail)
        assert detail.session_id == sess_1
        assert detail.title == "Packet A"
        assert len(detail.documents) == 1

        # Add report, finding, and QA turn to sess_1 so cascade delete is verified
        async with db_session_factory() as session, session.begin():
            session.add(
                AuditReportRow(
                    id="rep-purge-1",
                    session_id=sess_1,
                    job_id="job-purge-1",
                    corpus_snapshot_id="snap-v1",
                    playbook_version="v1",
                    retrieval_profile="bge_m3",
                    llm_model="deterministic",
                    overall_verdict="FAIL",
                    latencies_json={"total_ms": 10.0},
                    extracted_packet_json={},
                    disclaimer=UPL_DISCLAIMER_TEXT,
                )
            )
            session.add(
                AuditFindingRow(
                    id="find-purge-1",
                    report_id="rep-purge-1",
                    session_id=sess_1,
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    authority="CBSA",
                    rule_title="CI1",
                    verdict="FAIL",
                    severity="high",
                    rationale="Missing.",
                    citations_json=[],
                    evidence_facts_json={},
                    source="deterministic",
                )
            )
            session.add(
                QaTurnRow(
                    id="qa-purge-1",
                    session_id=sess_1,
                    question="Why?",
                    answer="Missing CI1.",
                    citations_json=[],
                    tool_steps_json=[],
                    retrieval_profile="bge_m3",
                    llm_model="deterministic",
                )
            )

        deleted = await mgr.delete_session(sess_1)
        assert deleted is True
        assert await store.list_prefix(f"sessions/{sess_1}/") == []
        assert await store.exists(doc_2.object_key) is True

        with pytest.raises(SessionNotFoundError):
            await mgr.get_session_detail(sess_1)

        async with db_session_factory() as session:
            assert await session.get(AuditSessionRow, sess_1) is None
            assert (
                await session.scalars(
                    select(SessionDocumentRow).where(SessionDocumentRow.session_id == sess_1)
                )
            ).all() == []
            assert (
                await session.scalars(
                    select(AuditReportRow).where(AuditReportRow.session_id == sess_1)
                )
            ).all() == []
            assert (
                await session.scalars(
                    select(AuditFindingRow).where(AuditFindingRow.session_id == sess_1)
                )
            ).all() == []
            assert (
                await session.scalars(select(QaTurnRow).where(QaTurnRow.session_id == sess_1))
            ).all() == []

    @pytest.mark.parametrize("bad_session_id", ["", "   ", "sess-1/sub", "../bad", "a\\b"])
    async def test_session_id_validation_rejects_empty_and_traversal(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        bad_session_id: str,
    ) -> None:
        store = InMemoryObjectStore()
        mgr = SessionManager(session_factory=db_session_factory, object_store=store)
        tx = TransactionProfile(direction="import", product_kind="hybrid")

        with pytest.raises(ValueError):
            await mgr.create_session(transaction=tx, session_id=bad_session_id)

        with pytest.raises(ValueError):
            await mgr.delete_session(bad_session_id)


class TestPacketAuditorAndEndToEndInvariants:
    async def test_rf2_zero_qdrant_writes_and_rf3_ambiguous_encryption(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        retriever, adapter = await _seed_corpus(db_session_factory, qdrant, snapshot_id="snap-v1")
        initial_points = (await qdrant.count(collection_name=adapter.collection_name)).count
        assert initial_points > 0

        def _forbid_qdrant_write(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("PacketAuditor must NEVER write to Qdrant!")

        monkeypatch.setattr(qdrant, "upsert", _forbid_qdrant_write)
        monkeypatch.setattr(qdrant, "delete", _forbid_qdrant_write)
        monkeypatch.setattr(qdrant, "create_collection", _forbid_qdrant_write)

        store = InMemoryObjectStore()
        mgr = SessionManager(session_factory=db_session_factory, object_store=store)
        tx = TransactionProfile(
            direction="export",
            product_kind="software",
            origin_country="CA",
            destination_country="US",
            end_user_type="commercial",
        )
        session_id = await mgr.create_session(transaction=tx, title="Ambiguous Crypto")
        await mgr.upload_document(
            session_id=session_id,
            filename="tech_spec.md",
            raw_bytes=b"# Tech Spec\nProduct uses AES encryption for data at rest.",
            document_role=DocumentRole.TECH_SPEC,
        )

        auditor = PacketAuditor(
            session_factory=db_session_factory,
            object_store=store,
            retriever=retriever,
            llm_port=DeterministicFallbackLlmAdapter(),
        )
        report = await auditor.run_audit(
            session_id=session_id,
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
        )

        assert (await qdrant.count(collection_name=adapter.collection_name)).count == initial_points
        assert report.overall_verdict == VerdictStatus.INSUFFICIENT_EVIDENCE
        assert report.disclaimer == UPL_DISCLAIMER_TEXT
        assert report.latencies.total_ms >= 0.0
        crypto_finding = next(
            f for f in report.findings if f.obligation_id == "GAC-CRYPTO-THRESHOLD"
        )
        assert crypto_finding.verdict == VerdictStatus.INSUFFICIENT_EVIDENCE
        assert crypto_finding.source == "deterministic"
        assert len(crypto_finding.citations) >= 1
        assert all(c.verified for c in crypto_finding.citations)

        await qdrant.close()

    async def test_french_royalty_violation_and_rf5_job_id_idempotency(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        retriever, _ = await _seed_corpus(db_session_factory, qdrant, snapshot_id="snap-v1")
        store = InMemoryObjectStore()
        mgr = SessionManager(session_factory=db_session_factory, object_store=store)
        queue = PostgresJobQueue(db_session_factory)

        tx = TransactionProfile(
            direction="import",
            product_kind="hybrid",
            origin_country="US",
            destination_country="CA",
            cusma_claimed=False,
            language="fr",
        )
        session_id = await mgr.create_session(transaction=tx, title="Import FR Royalties")
        await mgr.upload_document(
            session_id=session_id,
            filename="contrat.md",
            raw_bytes=(
                b"Redevance logicielle obligatoire : 12 500,00 CAD comme condition de vente."
            ),
            document_role=DocumentRole.CONTRACT,
        )
        await mgr.upload_document(
            session_id=session_id,
            filename="facture.md",
            raw_bytes=(
                "Exportateur : US Corp\n"
                "Importateur : Montreal Tech\n"
                "Description des marchandises : Routeur\n"
                "Code SH : 8517.62.00\n"
                "Pays d'origine : US\n"
                "Valeur déclarée : 50 000,00 CAD\n"
                "Inclut redevance logicielle : Non\n"
            ).encode(),
            document_role=DocumentRole.COMMERCIAL_INVOICE,
        )

        job_id = await queue.enqueue(
            JobType.PACKET_AUDIT,
            {"session_id": session_id, "corpus_snapshot_id": "snap-v1"},
            idempotency_key=f"audit:{session_id}:snap-v1",
        )
        # First claim with expired lease -> worker-1 runs audit
        claim_1 = await queue.claim_next("worker-1", lease_seconds=-1)
        assert claim_1 is not None and claim_1.id == job_id

        auditor = PacketAuditor(
            session_factory=db_session_factory,
            object_store=store,
            retriever=retriever,
            llm_port=DeterministicFallbackLlmAdapter(),
        )
        report_1 = await auditor.run_audit(
            session_id=session_id,
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
            job_id=claim_1.id,
        )
        assert report_1.overall_verdict == VerdictStatus.FAIL
        royalty_finding = next(
            f for f in report_1.findings if f.obligation_id == "CBSA-D13-ROYALTY-INCLUSION"
        )
        assert royalty_finding.verdict == VerdictStatus.FAIL
        assert len(royalty_finding.citations) >= 1

        # Preempted worker-1; worker-2 reclaims expired lease and re-runs same job_id (RF-5)
        claim_2 = await queue.claim_next("worker-2", lease_seconds=120)
        assert claim_2 is not None and claim_2.id == job_id
        assert claim_2.attempts == 2

        report_2 = await auditor.run_audit(
            session_id=session_id,
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
            job_id=claim_2.id,
        )
        await queue.complete(claim_2.id, result={"report_id": report_2.report_id})

        async with db_session_factory() as session:
            reports = (
                await session.scalars(
                    select(AuditReportRow).where(AuditReportRow.job_id == job_id)
                )
            ).all()
            findings = (
                await session.scalars(
                    select(AuditFindingRow).where(AuditFindingRow.session_id == session_id)
                )
            ).all()
            assert len(reports) == 1
            assert reports[0].id == report_2.report_id
            assert len(findings) == len(report_2.findings)
            obligation_ids = [f.obligation_id for f in findings]
            assert len(obligation_ids) == len(set(obligation_ids))

        await qdrant.close()

    async def test_rf5_stale_worker_fenced_by_auditor_and_compliance_worker(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        retriever, adapter = await _seed_corpus(db_session_factory, qdrant, snapshot_id="snap-v1")
        store = InMemoryObjectStore()
        mgr = SessionManager(session_factory=db_session_factory, object_store=store)
        queue = PostgresJobQueue(db_session_factory)

        tx = TransactionProfile(
            direction="import",
            product_kind="hybrid",
            origin_country="US",
            destination_country="CA",
            cusma_claimed=False,
        )
        session_id = await mgr.create_session(transaction=tx, title="Stale Lease Fencing")
        await mgr.upload_document(
            session_id=session_id,
            filename="contract.md",
            raw_bytes=b"Mandatory Software Royalty: CAD 10,000.00 as a condition of sale.",
            document_role=DocumentRole.CONTRACT,
        )
        await mgr.upload_document(
            session_id=session_id,
            filename="invoice.md",
            raw_bytes=(
                b"Exporter Name: US Corp\n"
                b"Importer Name: Maple Tech\n"
                b"Description of Goods: Optical Switch\n"
                b"HS Tariff Code: 8517.62.00\n"
                b"Country of Origin: US\n"
                b"Declared Value (CAD): 50,000.00\n"
                b"Includes Software Royalty: No\n"
            ),
            document_role=DocumentRole.COMMERCIAL_INVOICE,
        )

        job_id = await queue.enqueue(
            JobType.PACKET_AUDIT,
            {"session_id": session_id, "corpus_snapshot_id": "snap-v1"},
            idempotency_key=f"audit:{session_id}:snap-v1",
        )

        # worker-1 claims with expired lease; worker-2 reclaims (attempts=2) and runs to completion
        claim_1 = await queue.claim_next("worker-1", lease_seconds=-1)
        assert claim_1 is not None and claim_1.attempts == 1

        claim_2 = await queue.claim_next("worker-2", lease_seconds=120)
        assert claim_2 is not None and claim_2.attempts == 2

        auditor = PacketAuditor(
            session_factory=db_session_factory,
            object_store=store,
            retriever=retriever,
            llm_port=DeterministicFallbackLlmAdapter(),
        )
        winner_report = await auditor.run_audit(
            session_id=session_id,
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
            job_id=claim_2.id,
            expected_worker_id="worker-2",
            expected_attempts=2,
        )
        assert (
            await queue.complete(
                claim_2.id,
                result={"report_id": winner_report.report_id},
                worker_id="worker-2",
                expected_attempts=2,
            )
            is True
        )

        # Stale worker-1 attempts to persist audit -> raises StaleLeaseError, winner stays intact
        with pytest.raises(StaleLeaseError):
            await auditor.run_audit(
                session_id=session_id,
                corpus_snapshot_id="snap-v1",
                profile=RetrievalProfile.BGE_M3,
                job_id=claim_1.id,
                expected_worker_id="worker-1",
                expected_attempts=1,
            )

        async with db_session_factory() as session:
            reports = (
                await session.scalars(
                    select(AuditReportRow).where(AuditReportRow.job_id == job_id)
                )
            ).all()
            findings = (
                await session.scalars(
                    select(AuditFindingRow).where(AuditFindingRow.session_id == session_id)
                )
            ).all()
            sess_row = await session.get(AuditSessionRow, session_id)
            assert len(reports) == 1
            assert reports[0].id == winner_report.report_id
            assert len(findings) == len(winner_report.findings)
            assert sess_row is not None and sess_row.status == "completed"

        # ComplianceWorker.run_once handles StaleLeaseError cleanly on a reclaimed job
        session_id_2 = await mgr.create_session(transaction=tx, title="Worker Stale Lease")
        await mgr.upload_document(
            session_id=session_id_2,
            filename="contract.md",
            raw_bytes=b"Mandatory Software Royalty: CAD 5,000.00",
            document_role=DocumentRole.CONTRACT,
        )
        job_id_2 = await queue.enqueue(
            JobType.PACKET_AUDIT,
            {"session_id": session_id_2, "corpus_snapshot_id": "snap-v1"},
            idempotency_key=f"audit:{session_id_2}:snap-v1",
        )
        stale_claim = await queue.claim_next("worker-stale", lease_seconds=-1)
        assert stale_claim is not None

        # Another worker reclaims and finishes job_id_2 before worker-stale runs process/complete
        reclaim_2 = await queue.claim_next("worker-winner", lease_seconds=120)
        assert reclaim_2 is not None and reclaim_2.attempts == 2
        winner_2 = await auditor.run_audit(
            session_id=session_id_2,
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
            job_id=reclaim_2.id,
            expected_worker_id="worker-winner",
            expected_attempts=2,
        )
        assert (
            await queue.complete(
                reclaim_2.id,
                result={"report_id": winner_2.report_id},
                worker_id="worker-winner",
                expected_attempts=2,
            )
            is True
        )

        # Simulate ComplianceWorker executing stale_claim via process_job / run_once error handling
        worker = ComplianceWorker(
            settings=Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE),
            session_factory=db_session_factory,
            object_store=store,
            qdrant=qdrant,
            retrieval_port=adapter,
            llm_port=DeterministicFallbackLlmAdapter(),
            worker_id="worker-stale",
        )

        # Inject stale_claim so ComplianceWorker.run_once exercises StaleLeaseError handling
        async def _return_stale_claim(*_args: Any, **_kwargs: Any) -> Any:
            return stale_claim

        worker._queue.claim_next = _return_stale_claim  # type: ignore[method-assign]
        handled = await worker.run_once()
        assert handled is True

        async with db_session_factory() as session:
            job_row = await session.get(JobRow, job_id_2)
            sess_row_2 = await session.get(AuditSessionRow, session_id_2)
            reports_2 = (
                await session.scalars(
                    select(AuditReportRow).where(AuditReportRow.job_id == job_id_2)
                )
            ).all()
            assert job_row is not None
            assert job_row.status == JobStatus.COMPLETED.value
            assert job_row.worker_id == "worker-winner"
            assert sess_row_2 is not None and sess_row_2.status == "completed"
            assert len(reports_2) == 1
            assert reports_2[0].id == winner_2.report_id

        await qdrant.close()

    async def test_rf5_stale_worker_mid_flight_exception_preserves_completed_session(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        retriever, adapter = await _seed_corpus(db_session_factory, qdrant, snapshot_id="snap-v1")
        store = InMemoryObjectStore()
        mgr = SessionManager(session_factory=db_session_factory, object_store=store)
        queue = PostgresJobQueue(db_session_factory)

        tx = TransactionProfile(
            direction="import",
            product_kind="hybrid",
            origin_country="US",
            destination_country="CA",
            cusma_claimed=False,
        )

        # 1. PacketAuditor.run_audit mid-flight ReadTimeout after lease stolen
        session_id_1 = await mgr.create_session(transaction=tx, title="Midflight Auditor Guard")
        await mgr.upload_document(
            session_id=session_id_1,
            filename="contract.md",
            raw_bytes=b"Mandatory Software Royalty: CAD 8,000.00 as a condition of sale.",
            document_role=DocumentRole.CONTRACT,
        )
        job_id_1 = await queue.enqueue(
            JobType.PACKET_AUDIT,
            {"session_id": session_id_1, "corpus_snapshot_id": "snap-v1"},
            idempotency_key=f"audit:{session_id_1}:snap-v1",
        )
        claim_a = await queue.claim_next("worker-a", lease_seconds=-1)
        assert claim_a is not None and claim_a.attempts == 1

        entered_retrieve = asyncio.Event()
        release_worker_a = asyncio.Event()

        async def _pausing_retrieve(*args: Any, **kwargs: Any) -> Any:
            entered_retrieve.set()
            await release_worker_a.wait()
            raise httpx.ReadTimeout("simulated model-service timeout for stale worker-a")

        pausing_retriever = HybridRetriever(
            qdrant=qdrant,
            model_port=adapter,
            session_factory=db_session_factory,
        )
        monkeypatch.setattr(pausing_retriever, "retrieve", _pausing_retrieve)

        stale_auditor = PacketAuditor(
            session_factory=db_session_factory,
            object_store=store,
            retriever=pausing_retriever,
            llm_port=DeterministicFallbackLlmAdapter(),
        )
        winner_auditor = PacketAuditor(
            session_factory=db_session_factory,
            object_store=store,
            retriever=retriever,
            llm_port=DeterministicFallbackLlmAdapter(),
        )

        worker_a_task = asyncio.create_task(
            stale_auditor.run_audit(
                session_id=session_id_1,
                corpus_snapshot_id="snap-v1",
                profile=RetrievalProfile.BGE_M3,
                job_id=claim_a.id,
                expected_worker_id="worker-a",
                expected_attempts=1,
            )
        )
        await entered_retrieve.wait()

        # Worker B reclaims expired lease and completes the audit cleanly
        claim_b = await queue.claim_next("worker-b", lease_seconds=120)
        assert claim_b is not None and claim_b.attempts == 2
        winner_report = await winner_auditor.run_audit(
            session_id=session_id_1,
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
            job_id=claim_b.id,
            expected_worker_id="worker-b",
            expected_attempts=2,
        )
        assert (
            await queue.complete(
                claim_b.id,
                result={"report_id": winner_report.report_id},
                worker_id="worker-b",
                expected_attempts=2,
            )
            is True
        )

        # Unblock stale Worker A -> raises ReadTimeout, must NOT mark session failed
        release_worker_a.set()
        with pytest.raises(httpx.ReadTimeout):
            await worker_a_task

        async with db_session_factory() as session:
            sess_row_1 = await session.get(AuditSessionRow, session_id_1)
            reports_1 = (
                await session.scalars(
                    select(AuditReportRow).where(AuditReportRow.session_id == session_id_1)
                )
            ).all()
            assert sess_row_1 is not None and sess_row_1.status == "completed"
            assert len(reports_1) == 1
            assert reports_1[0].id == winner_report.report_id
            assert (await session.get(JobRow, job_id_1)) is not None

        # 2. ComplianceWorker.run_once mid-flight ReadTimeout after lease stolen
        session_id_2 = await mgr.create_session(transaction=tx, title="Midflight Worker Guard")
        await mgr.upload_document(
            session_id=session_id_2,
            filename="contract.md",
            raw_bytes=b"Mandatory Software Royalty: CAD 9,000.00 as a condition of sale.",
            document_role=DocumentRole.CONTRACT,
        )
        job_id_2 = await queue.enqueue(
            JobType.PACKET_AUDIT,
            {"session_id": session_id_2, "corpus_snapshot_id": "snap-v1"},
            idempotency_key=f"audit:{session_id_2}:snap-v1",
        )

        entered_embed = asyncio.Event()
        release_embed = asyncio.Event()

        class _TimeoutOnceAdapter(DeterministicFakeRetrievalAdapter):
            async def embed_query(self, text: str) -> Any:
                entered_embed.set()
                await release_embed.wait()
                raise httpx.ReadTimeout("simulated worker-a embed timeout")

        worker_a = ComplianceWorker(
            settings=Settings(
                _env_file=None, sovereign_mode=SovereignMode.ENCLAVE, worker_lease_seconds=-1
            ),
            session_factory=db_session_factory,
            object_store=store,
            qdrant=qdrant,
            retrieval_port=_TimeoutOnceAdapter(RetrievalProfile.BGE_M3),
            llm_port=DeterministicFallbackLlmAdapter(),
            worker_id="worker-a",
        )
        worker_a_run = asyncio.create_task(worker_a.run_once())
        await entered_embed.wait()

        # Worker B reclaims expired lease and finishes via real ComplianceWorker
        worker_b = ComplianceWorker(
            settings=Settings(
                _env_file=None, sovereign_mode=SovereignMode.ENCLAVE, worker_lease_seconds=120
            ),
            session_factory=db_session_factory,
            object_store=store,
            qdrant=qdrant,
            retrieval_port=adapter,
            llm_port=DeterministicFallbackLlmAdapter(),
            worker_id="worker-b",
        )
        assert await worker_b.run_once() is True

        release_embed.set()
        assert await worker_a_run is True

        async with db_session_factory() as session:
            sess_row_2 = await session.get(AuditSessionRow, session_id_2)
            job_row_2 = await session.get(JobRow, job_id_2)
            reports_2 = (
                await session.scalars(
                    select(AuditReportRow).where(AuditReportRow.session_id == session_id_2)
                )
            ).all()
            assert sess_row_2 is not None and sess_row_2.status == "completed"
            assert job_row_2 is not None and job_row_2.status == JobStatus.COMPLETED.value
            assert job_row_2.worker_id == "worker-b"
            assert len(reports_2) == 1

        await qdrant.close()

    async def test_gep45_corpus_drift_v1_to_v2_flips_pass_to_fail(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        retriever, _ = await _seed_corpus(db_session_factory, qdrant, snapshot_id="snap-v1")
        patched_gep45 = (
            "## GEP-45-Sec-3 Eligible Destinations, Conditions, and Exclusions\n\n"
            "General Export Permit No. 45 (GEP-45) authorizes exports to the eligible "
            "destinations listed below (KR removed by v2 amendment).\n\n"
            "**Eligible Destination Countries (ISO-2 Codes):**\n\n"
            "AT, AU, BE, CA, CH, DE, FR, GB, JP, NL, NZ, SE, US.\n"
        )
        await _seed_corpus(
            db_session_factory,
            qdrant,
            snapshot_id="snap-v2",
            patch_markdown=("GAC-GEP-45", "GEP-45-Sec-3", patched_gep45),
        )

        store = InMemoryObjectStore()
        mgr = SessionManager(session_factory=db_session_factory, object_store=store)
        tx = TransactionProfile(
            direction="export",
            product_kind="software",
            origin_country="CA",
            destination_country="KR",
            end_user_type="commercial",
        )
        session_id = await mgr.create_session(transaction=tx, title="Export Crypto to KR")
        await mgr.upload_document(
            session_id=session_id,
            filename="tech.md",
            raw_bytes=(
                b"Uses Encryption: Yes\nSymmetric Key Length: 256 bits\nMass-Market Retail: No\n"
            ),
            document_role=DocumentRole.TECH_SPEC,
        )

        auditor = PacketAuditor(
            session_factory=db_session_factory,
            object_store=store,
            retriever=retriever,
            llm_port=DeterministicFallbackLlmAdapter(),
        )

        v1_report = await auditor.run_audit(
            session_id=session_id,
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
        )
        v1_crypto = next(
            f for f in v1_report.findings if f.obligation_id == "GAC-CRYPTO-THRESHOLD"
        )
        assert v1_crypto.verdict == VerdictStatus.PASS
        assert v1_report.overall_verdict == VerdictStatus.PASS

        v2_report = await auditor.run_audit(
            session_id=session_id,
            corpus_snapshot_id="snap-v2",
            profile=RetrievalProfile.BGE_M3,
        )
        v2_crypto = next(
            f for f in v2_report.findings if f.obligation_id == "GAC-CRYPTO-THRESHOLD"
        )
        assert v2_crypto.verdict == VerdictStatus.FAIL
        assert v2_report.overall_verdict == VerdictStatus.FAIL

        await qdrant.close()

    async def test_llm_adjudicated_obligation_downgraded_on_fake_citation_and_empty_playbook(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        retriever, _ = await _seed_corpus(db_session_factory, qdrant, snapshot_id="snap-v1")
        store = InMemoryObjectStore()
        mgr = SessionManager(session_factory=db_session_factory, object_store=store)

        # Custom YAML playbook requiring LLM adjudication
        pb_dir = tmp_path / "playbooks"
        pb_dir.mkdir()
        (pb_dir / "custom_v1.yaml").write_text(
            (
                "version: v1\n"
                "authority: GAC\n"
                "playbook_id: custom_v1\n"
                "title: Custom LLM Adjudication\n"
                "obligations:\n"
                "  - obligation_id: GAC-LLM-CHECK\n"
                "    authority: GAC\n"
                "    title: Custom LLM Check\n"
                "    severity: high\n"
                '    query_hint: "GEP-45 cryptography eligible destinations"\n'
                "    deterministic_rule_ids: []\n"
                "    requires_llm_adjudication: true\n"
                "    when:\n"
                "      directions:\n"
                "        - export\n"
            ),
            encoding="utf-8",
        )
        registry = PlaybookRegistry(playbook_dir=pb_dir, version="v1")

        # Hallucinated citation returned with PASS -> must downgrade to INSUFFICIENT_EVIDENCE
        bad_llm = ScriptedLlmAdapter(
            responses=[
                CandidateFinding(
                    obligation_id="GAC-LLM-CHECK",
                    authority=Authority.GAC,
                    rule_title="Custom LLM Check",
                    verdict=VerdictStatus.PASS,
                    rationale="Looks clear.",
                    citations=[
                        CitationClaim(
                            doc_id="GAC-GEP-45",
                            section_id="Section-99-Fake",
                            verbatim_quote="This quote is completely fabricated and hallucinated.",
                        )
                    ],
                )
            ]
        )

        tx_export = TransactionProfile(
            direction="export", product_kind="software", destination_country="US"
        )
        sess_llm = await mgr.create_session(transaction=tx_export, title="LLM Hallucination Guard")
        await mgr.upload_document(
            session_id=sess_llm,
            filename="tech.md",
            raw_bytes=b"Uses Encryption: No",
            document_role=DocumentRole.TECH_SPEC,
        )

        auditor = PacketAuditor(
            session_factory=db_session_factory,
            object_store=store,
            retriever=retriever,
            llm_port=bad_llm,
            playbook_registry=registry,
        )
        rep = await auditor.run_audit(
            session_id=sess_llm,
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
        )
        assert len(rep.findings) == 1
        assert rep.findings[0].verdict == VerdictStatus.INSUFFICIENT_EVIDENCE
        assert rep.findings[0].downgrade_reason == "unverified_citation"
        assert rep.findings[0].source == "llm_verified"
        assert rep.overall_verdict == VerdictStatus.INSUFFICIENT_EVIDENCE

        # Empty obligations -> INSUFFICIENT_EVIDENCE (never PASS)
        tx_import = TransactionProfile(
            direction="import", product_kind="software", destination_country="CA"
        )
        sess_empty = await mgr.create_session(transaction=tx_import, title="No Matching Rules")
        rep_empty = await auditor.run_audit(
            session_id=sess_empty,
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
        )
        assert rep_empty.findings == []
        assert rep_empty.overall_verdict == VerdictStatus.INSUFFICIENT_EVIDENCE

        await qdrant.close()


class TestScopedQaEngine:
    async def test_scoped_qa_bounded_tool_steps_verified_citations_and_persistence(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        retriever, _ = await _seed_corpus(db_session_factory, qdrant, snapshot_id="snap-v1")
        store = InMemoryObjectStore()
        mgr = SessionManager(session_factory=db_session_factory, object_store=store)

        tx = TransactionProfile(
            direction="import",
            product_kind="hardware",
            origin_country="US",
            destination_country="CA",
            cusma_claimed=True,
        )
        session_id = await mgr.create_session(transaction=tx, title="CUSMA RVC Question")
        await mgr.upload_document(
            session_id=session_id,
            filename="bom.md",
            raw_bytes=(
                b"Transaction Value: 1000.00 CAD\n"
                b"Non-Originating Value: 350.00 CAD\n"
                b"HS Tariff Change Satisfied: Yes\n"
            ),
            document_role=DocumentRole.BOM_SUMMARY,
        )

        # Fallback adapter returns grounded substring from retrieved clause
        qa_engine = ScopedQaEngine(
            session_factory=db_session_factory,
            object_store=store,
            retriever=retriever,
            llm_port=DeterministicFallbackLlmAdapter(),
        )
        ans = await qa_engine.ask(
            session_id=session_id,
            question="Does our BOM satisfy the CUSMA Regional Value Content 60% threshold?",
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
        )
        assert isinstance(ans, QaAnswer)
        assert ans.session_id == session_id
        assert 1 <= len(ans.tool_steps) <= 3
        assert ans.disclaimer == UPL_DISCLAIMER_TEXT
        assert len(ans.citations) >= 1
        assert all(c.verified for c in ans.citations)

        # Persisted in qa_turns
        async with db_session_factory() as session:
            turns = (
                await session.scalars(select(QaTurnRow).where(QaTurnRow.session_id == session_id))
            ).all()
            assert len(turns) == 1
            assert turns[0].id == ans.turn_id
            assert len(turns[0].tool_steps_json) <= 3

        # Scripted LLM mixing 1 real quote and 1 hallucinated quote -> only verified survives
        def _mixed_qa_responder(sys_prompt: str, user_prompt: str, schema: type[Any]) -> Any:
            return schema.model_validate(
                {
                    "answer": "RVC is 65.0%, exceeding the 60% transaction value threshold.",
                    "citations": [
                        {
                            "doc_id": "CUSMA-4B",
                            "section_id": "CUSMA-4B",
                            "verbatim_quote": (
                                "Regional Value Content (RVC) of not less than 60 percent "
                                "under the Transaction Value method"
                            ),
                        },
                        {
                            "doc_id": "CUSMA-4B",
                            "section_id": "Section-99-Fake",
                            "verbatim_quote": "Completely fabricated citation text.",
                        },
                    ],
                }
            )

        qa_scripted = ScopedQaEngine(
            session_factory=db_session_factory,
            object_store=store,
            retriever=retriever,
            llm_port=ScriptedLlmAdapter(responses=[_mixed_qa_responder]),
        )
        ans2 = await qa_scripted.ask(
            session_id=session_id,
            question="Explain CUSMA Annex 4-B Regional Value Content 60 percent transaction value",
            corpus_snapshot_id="snap-v1",
            profile=RetrievalProfile.BGE_M3,
        )
        assert len(ans2.tool_steps) <= 3
        assert len(ans2.citations) == 1
        assert ans2.citations[0].section_id == "CUSMA-4B"
        assert ans2.citations[0].verified is True

        await qdrant.close()
