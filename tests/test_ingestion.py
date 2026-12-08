"""TDD tests for Task 3: corpus fetcher, Docling parser, offline chunker, xref & dual indexer."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.adapters.bge_http_adapter import DeterministicFakeRetrievalAdapter
from compliance_copilot.adapters.s3_object_store import InMemoryObjectStore
from compliance_copilot.audit.deterministic_rules import DEFAULT_GEP45_COUNTRIES
from compliance_copilot.config import Settings
from compliance_copilot.db.models import (
    CitationEdgeRow,
    CorpusSnapshotRow,
    ParentSectionRow,
    RegulatoryDocumentRow,
)
from compliance_copilot.domain.models import Authority, RetrievalProfile, SovereignMode
from compliance_copilot.ingestion import (
    ChunkingOutput,
    CitationEdgeRecord,
    CorpusFetcher,
    CorpusIndexer,
    CorpusSnapshotSummary,
    DoclingParser,
    FetchedCorpusDoc,
    HierarchicalChunker,
    ParentSectionRecord,
    ParsedDocument,
    ParsedSection,
    RegulatoryChunk,
    extract_cross_references,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "corpus_manifest.yaml"
TOKENIZER_PATH = (
    REPO_ROOT / "src" / "compliance_copilot" / "assets" / "tokenizer" / "tokenizer.json"
)


class TestOfflineTokenizerAndNoForbiddenImports:
    def test_offline_tokenizer_loads_with_hf_hub_offline_and_zero_tiktoken(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
        assert TOKENIZER_PATH.is_file()

        chunker = HierarchicalChunker(max_tokens=128, overlap_tokens=16)
        count = chunker.count_tokens(
            "CBSA Memorandum D13-4-7 requires inclusion of mandatory software royalties."
        )
        assert count > 5
        assert "tiktoken" not in sys.modules
        assert "langchain" not in sys.modules
        assert "langchain_text_splitters" not in sys.modules


class TestDoclingParser:
    def test_parse_markdown_preserves_headings_section_ids_pages_and_tables(self) -> None:
        md = (
            b"<!-- page: 1 -->\n"
            b"# GAC Export Control List Group 5\n\n"
            b"<!-- section: 5-2.A.2 -->\n"
            b"## 5-2.A.2 Information Security Systems\n\n"
            b"| Parameter | Threshold | Status |\n"
            b"|---|---|---|\n"
            b"| Symmetric key | > 56 bits | Controlled |\n\n"
            b"<!-- page: 2 -->\n"
            b"Note 3: Mass-market cryptography exclusion applies when retail conditions "
            b"are met.\n\n"
            b"## 5-2.D.2 Software for Information Security\n"
            b"See GEP-45 for eligible destinations.\n"
        )

        parser = DoclingParser()
        parsed = parser.parse_bytes(
            doc_id="GAC-ECL-5-2",
            authority=Authority.GAC,
            filename="gac_ecl_5_2.md",
            raw=md,
            title="ECL Category 5 Part 2",
        )

        assert isinstance(parsed, ParsedDocument)
        assert parsed.doc_id == "GAC-ECL-5-2"
        assert parsed.authority == Authority.GAC
        assert len(parsed.sections) >= 2

        sec_a2 = next(s for s in parsed.sections if s.section_id == "5-2.A.2")
        assert sec_a2.page_start == 1
        assert sec_a2.page_end == 2
        assert "| Symmetric key | > 56 bits | Controlled |" in sec_a2.markdown
        assert "Note 3:" in sec_a2.markdown
        assert any("5-2.A.2" in h for h in sec_a2.heading_path)

        sec_d2 = next(s for s in parsed.sections if s.section_id == "5-2.D.2")
        assert sec_d2.page_start == 2

    def test_parse_html_via_docling_converter_offline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        html = (
            b"<html><body>"
            b"<h1>CBSA D13-4-7</h1>"
            b"<h2>D13-4-7 Royalties and Licence Fees</h2>"
            b"<p>Mandatory royalties paid as a condition of sale are dutiable.</p>"
            b"</body></html>"
        )
        parser = DoclingParser()
        parsed = parser.parse_bytes(
            doc_id="CBSA-D13-4-7",
            authority=Authority.CBSA,
            filename="d13_4_7.html",
            raw=html,
        )
        assert parsed.doc_id == "CBSA-D13-4-7"
        assert any("Mandatory royalties" in s.markdown for s in parsed.sections)

    def test_parse_pdf_via_injected_docling_converter_and_offline_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeDoc:
            def export_to_markdown(self, **kwargs: Any) -> str:
                return (
                    "# CUSMA Annex 5-A\n\n"
                    "<!-- section: CUSMA-5A -->\n"
                    "## CUSMA-5A Minimum Data Elements\n\n"
                    "Nine mandatory data elements are required.\n"
                    "<!-- page_break -->\n"
                    "Authorized signature and date are mandatory.\n"
                )

        class _FakeConverter:
            def convert(self, source: Any) -> Any:
                return SimpleNamespace(document=_FakeDoc())

        parser_mocked = DoclingParser(converter=_FakeConverter())  # type: ignore[arg-type]
        parsed_mock = parser_mocked.parse_bytes(
            doc_id="CUSMA-5A",
            authority=Authority.CUSMA,
            filename="cusma_5a.pdf",
            raw=b"%PDF-1.4 dummy",
        )
        sec = next(s for s in parsed_mock.sections if s.section_id == "CUSMA-5A")
        assert sec.page_start == 1
        assert sec.page_end == 2
        assert "Nine mandatory data elements" in sec.markdown

        # Also test real minimal PDF bytes under HF_HUB_OFFLINE=1
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        minimal_pdf = (
            b"%PDF-1.4\n"
            b"1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
            b"2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n"
            b"3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>endobj\n"
            b"4 0 obj<< /Length 55 >>stream\n"
            b"BT /F1 12 Tf 72 720 Td (D13-11-6 Software Valuation) Tj ET\n"
            b"endstream\nendobj\n"
            b"5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n"
            b"xref\n0 6\n"
            b"0000000000 65535 f \n"
            b"0000000009 00000 n \n"
            b"0000000058 00000 n \n"
            b"0000000115 00000 n \n"
            b"0000000241 00000 n \n"
            b"0000000346 00000 n \n"
            b"trailer<< /Size 6 /Root 1 0 R >>\nstartxref\n416\n%%EOF\n"
        )
        parser_real = DoclingParser()
        parsed_real = parser_real.parse_bytes(
            doc_id="CBSA-D13-11-6",
            authority=Authority.CBSA,
            filename="d13_11_6.pdf",
            raw=minimal_pdf,
        )
        assert parsed_real.sections
        assert any("D13-11-6 Software Valuation" in s.markdown for s in parsed_real.sections)


class TestHierarchicalChunker:
    def test_contextual_header_table_and_note_preservation_and_deterministic_uuid5(self) -> None:
        table_and_note = (
            "Introductory clause explaining controlled encryption classification.\n\n"
            "| Category | Key Length | Control Status | Permit |\n"
            "|---|---|---|---|\n"
            "| 5A002.a.1 | > 56 bits | Controlled | Individual or GEP-45 |\n"
            "| 5D002.c.1 | > 56 bits | Controlled | Individual or GEP-45 |\n\n"
            "Note 3: Cryptography Note does not control mass-market items generally "
            "available to the public at retail without restriction.\n\n"
            + ("Additional regulatory compliance guidance sentence for pagination. " * 25)
        )
        doc = ParsedDocument(
            doc_id="GAC-ECL-5-2",
            authority=Authority.GAC,
            sha256="abc123",
            title="ECL Category 5 Part 2",
            sections=[
                ParsedSection(
                    section_id="5-2.A.2",
                    heading_path=["Group 5", "5-2.A.2 Information Security"],
                    page_start=3,
                    page_end=4,
                    markdown=table_and_note,
                )
            ],
        )

        chunker = HierarchicalChunker(max_tokens=80, overlap_tokens=16)
        out1: ChunkingOutput = chunker.chunk(doc)
        out2: ChunkingOutput = chunker.chunk(doc)

        assert len(out1.parents) == 1
        assert isinstance(out1.parents[0], ParentSectionRecord)
        assert len(out1.chunks) >= 2

        expected_prefix = "[GAC | GAC-ECL-5-2 | Group 5 > 5-2.A.2 Information Security | p.3]"
        for chunk in out1.chunks:
            assert isinstance(chunk, RegulatoryChunk)
            assert chunk.contextual_text.startswith(expected_prefix)
            assert uuid.UUID(chunk.chunk_id).version == 5
            assert chunk.token_count > 0

        # Deterministic UUIDv5
        assert [c.chunk_id for c in out1.chunks] == [c.chunk_id for c in out2.chunks]

        # Table and immediately adjacent Note 3 must stay together in the same chunk
        table_chunks = [c for c in out1.chunks if "| 5A002.a.1 |" in c.raw_text]
        assert len(table_chunks) == 1
        assert "| 5D002.c.1 |" in table_chunks[0].raw_text
        assert "Note 3: Cryptography Note" in table_chunks[0].raw_text


class TestCrossReferenceExtractor:
    def test_extracts_canonical_cross_reference_patterns(self) -> None:
        parent = ParentSectionRecord(
            parent_id="GAC-ECL-5-2::5-2.A.2",
            doc_id="GAC-ECL-5-2",
            authority=Authority.GAC,
            section_id="5-2.A.2",
            heading_path=["5-2.A.2"],
            page_start=1,
            page_end=1,
            markdown_text=(
                "Subject to Note 3 and Note 3 again, see GEP-45 and GEP-41, "
                "CBSA D13-11-6, CUSMA Annex 5-A, Customs Act Section 48.5, and Item 5400."
            ),
        )
        edges = extract_cross_references(parent)
        assert all(isinstance(e, CitationEdgeRecord) for e in edges)
        refs = [e.target_ref for e in edges]
        assert "Note 3" in refs
        assert "GEP-45" in refs
        assert "GEP-41" in refs
        assert "D13-11-6" in refs
        assert "Annex 5-A" in refs
        assert "Section 48.5" in refs
        assert "Item 5400" in refs
        # Deduplicated
        assert len(refs) == len(set(refs))


class TestCorpusFetcherAndSeedCorpus:
    async def test_enclave_fetch_uses_zero_http_calls_and_caches_in_object_store(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fail_http(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Outbound HTTP call is forbidden in SOVEREIGN_MODE=enclave")

        monkeypatch.setattr(httpx.AsyncClient, "get", _fail_http)

        settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
        store = InMemoryObjectStore()
        fetcher = CorpusFetcher(settings=settings, object_store=store, seed_root=REPO_ROOT)

        docs = await fetcher.fetch_all(MANIFEST_PATH, snapshot_id="snap-v1")
        assert len(docs) >= 16
        assert all(isinstance(d, FetchedCorpusDoc) for d in docs)

        # Cached in ObjectStore
        cached_keys = await store.list_prefix("corpus/snap-v1/")
        assert len(cached_keys) == len(docs)

        # Parse all docs and verify canonical section IDs + GEP-45 country coverage
        parser = DoclingParser()
        all_section_ids: set[str] = set()
        gep45_text = ""
        for doc in docs:
            parsed = parser.parse_bytes(
                doc_id=doc.doc_id,
                authority=doc.authority,
                filename=doc.filename,
                raw=doc.raw_bytes,
                title=doc.title,
            )
            for sec in parsed.sections:
                all_section_ids.add(sec.section_id)
                if sec.section_id == "GEP-45-Sec-3":
                    gep45_text = sec.markdown

        required_sections = {
            "D1-4-1",
            "D11-4-2",
            "D11-4-34",
            "D13-4-7",
            "D13-11-6",
            "D19-10-2",
            "D20-1-1",
            "CUSMA-4",
            "CUSMA-4B",
            "CUSMA-5",
            "CUSMA-5A",
            "CUSMA-19",
            "GAC-ECH",
            "5-2.A.2",
            "5-2.D.2",
            "GAC-ITEM-5400",
            "GAC-GEP-41",
            "GEP-45-Sec-3",
        }
        assert required_sections.issubset(all_section_ids)
        for code in ("DE", "GB", "FR", "JP", "KR", "US", "AU"):
            assert code in gep45_text
        for code in DEFAULT_GEP45_COUNTRIES:
            assert code in gep45_text
        for excluded in ("CN", "RU", "IR", "KP", "BY", "SY", "VE", "MM"):
            assert excluded in gep45_text  # listed in exclusion notice


class TestCorpusIndexer:
    async def test_ingest_snapshot_dual_index_xref_resolution_and_drift_patch(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
        store = InMemoryObjectStore()
        fetcher = CorpusFetcher(settings=settings, object_store=store, seed_root=REPO_ROOT)
        parser = DoclingParser()
        chunker = HierarchicalChunker(max_tokens=384, overlap_tokens=48)
        qdrant = AsyncQdrantClient(":memory:")
        adapter = DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3)

        indexer = CorpusIndexer(
            fetcher=fetcher,
            parser=parser,
            chunker=chunker,
            qdrant=qdrant,
            session_factory=db_session_factory,
            manifest_path=MANIFEST_PATH,
        )

        summary_v1: CorpusSnapshotSummary = await indexer.ingest_snapshot(
            snapshot_label="v1-baseline",
            profiles=[adapter],
            snapshot_id="snap-v1",
        )
        assert summary_v1.corpus_snapshot_id == "snap-v1"
        assert summary_v1.document_count >= 16
        assert summary_v1.parent_count >= 18
        assert summary_v1.chunk_count >= summary_v1.parent_count
        assert summary_v1.edge_count >= 4
        assert summary_v1.collections_indexed == ["compliance_bge_m3"]

        # Verify Qdrant collection schema & payloads
        collection_info = await qdrant.get_collection("compliance_bge_m3")
        dense_cfg = collection_info.config.params.vectors
        assert isinstance(dense_cfg, dict)
        assert dense_cfg["dense"].size == 1024
        assert dense_cfg["dense"].distance == Distance.COSINE
        assert collection_info.config.params.sparse_vectors is not None
        assert "sparse" in collection_info.config.params.sparse_vectors

        v1_scroll, _ = await qdrant.scroll(
            collection_name="compliance_bge_m3",
            scroll_filter=Filter(
                must=[FieldCondition(key="corpus_snapshot_id", match=MatchValue(value="snap-v1"))]
            ),
            limit=5,
            with_payload=True,
        )
        assert v1_scroll
        sample_payload = v1_scroll[0].payload or {}
        for key in (
            "chunk_id",
            "corpus_snapshot_id",
            "doc_id",
            "authority",
            "section_id",
            "heading_path",
            "page_start",
            "page_end",
            "text",
            "raw_text",
            "parent_id",
        ):
            assert key in sample_payload

        # Verify Postgres rows and cross-reference resolution
        async with db_session_factory() as session:
            snap_row = await session.get(CorpusSnapshotRow, "snap-v1")
            assert snap_row is not None
            assert snap_row.document_count == summary_v1.document_count

            docs_count = (
                await session.execute(
                    select(RegulatoryDocumentRow).where(
                        RegulatoryDocumentRow.corpus_snapshot_id == "snap-v1"
                    )
                )
            ).scalars().all()
            assert len(docs_count) == summary_v1.document_count

            parents = (
                await session.execute(
                    select(ParentSectionRow).where(
                        ParentSectionRow.corpus_snapshot_id == "snap-v1"
                    )
                )
            ).scalars().all()
            assert len(parents) == summary_v1.parent_count

            edges = (
                await session.execute(
                    select(CitationEdgeRow).where(
                        CitationEdgeRow.corpus_snapshot_id == "snap-v1"
                    )
                )
            ).scalars().all()
            gep45_edges = [e for e in edges if e.target_ref == "GEP-45"]
            assert gep45_edges
            assert any(
                e.target_doc_id == "GAC-GEP-45" and e.target_section_id == "GEP-45-Sec-3"
                for e in gep45_edges
            )

        # Ingest v2 drift snapshot patching GEP-45-Sec-3
        patched_md = (
            "GEP-45 Amendment v2: Germany (DE) is removed from General Export Permit No. 45 "
            "eligibility. Eligible countries: AU, FR, GB, JP, KR, US."
        )
        summary_v2 = await indexer.ingest_snapshot(
            snapshot_label="v2-gep45-drift",
            profiles=[adapter],
            snapshot_id="snap-v2",
            patch_markdown=("GAC-GEP-45", "GEP-45-Sec-3", patched_md),
        )
        assert summary_v2.snapshot_hash != summary_v1.snapshot_hash

        # Both snap-v1 and snap-v2 coexist cleanly in Qdrant without overwriting each other
        v1_after, _ = await qdrant.scroll(
            collection_name="compliance_bge_m3",
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="corpus_snapshot_id", match=MatchValue(value="snap-v1")),
                    FieldCondition(key="section_id", match=MatchValue(value="GEP-45-Sec-3")),
                ]
            ),
            limit=10,
            with_payload=True,
        )
        v2_after, _ = await qdrant.scroll(
            collection_name="compliance_bge_m3",
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="corpus_snapshot_id", match=MatchValue(value="snap-v2")),
                    FieldCondition(key="section_id", match=MatchValue(value="GEP-45-Sec-3")),
                ]
            ),
            limit=10,
            with_payload=True,
        )
        assert v1_after
        assert v2_after
        assert "DE" in (v1_after[0].payload or {})["raw_text"]
        assert "Germany (DE) is removed" in (v2_after[0].payload or {})["raw_text"]

        await qdrant.close()
