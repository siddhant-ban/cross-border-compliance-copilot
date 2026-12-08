"""TDD tests for Task 4: Native Qdrant RRF HybridRetriever with 1-hop xref expansion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    Fusion,
    FusionQuery,
    Prefetch,
    SparseVectorParams,
    VectorParams,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.adapters.bge_http_adapter import DeterministicFakeRetrievalAdapter
from compliance_copilot.adapters.s3_object_store import InMemoryObjectStore
from compliance_copilot.config import Settings
from compliance_copilot.db.models import CitationEdgeRow, ParentSectionRow
from compliance_copilot.domain.models import Authority, RetrievalProfile, SovereignMode
from compliance_copilot.ingestion import (
    CorpusFetcher,
    CorpusIndexer,
    DoclingParser,
    HierarchicalChunker,
)
from compliance_copilot.retrieval import HybridRetriever, RetrievalBundle, RetrievedClause

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "corpus_manifest.yaml"


async def _build_seeded_indexer(
    db_session_factory: async_sessionmaker[AsyncSession],
    qdrant: AsyncQdrantClient,
) -> tuple[CorpusIndexer, DeterministicFakeRetrievalAdapter]:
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
    return indexer, adapter


class TestHybridRetrieverRrfAndXref:
    async def test_rrf_dense_sparse_fusion_and_parent_hydration(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        indexer, adapter = await _build_seeded_indexer(db_session_factory, qdrant)
        await indexer.ingest_snapshot(
            snapshot_label="v1-baseline",
            profiles=[adapter],
            snapshot_id="snap-v1",
        )

        observed_calls: list[dict[str, Any]] = []
        original_query_points = qdrant.query_points

        async def _spy_query_points(*args: Any, **kwargs: Any) -> Any:
            observed_calls.append({"args": args, "kwargs": kwargs})
            return await original_query_points(*args, **kwargs)

        monkeypatch.setattr(qdrant, "query_points", _spy_query_points)

        retriever = HybridRetriever(
            qdrant=qdrant,
            model_port=adapter,
            session_factory=db_session_factory,
        )
        bundle = await retriever.retrieve(
            query="CBSA Memorandum D13-4-7 mandatory software royalties adjustments price paid",
            corpus_snapshot_id="snap-v1",
            top_k=5,
        )

        assert isinstance(bundle, RetrievalBundle)
        assert bundle.profile == RetrievalProfile.BGE_M3
        assert bundle.corpus_snapshot_id == "snap-v1"
        assert bundle.retrieve_ms >= 0.0
        assert bundle.rerank_ms >= 0.0
        assert bundle.clauses

        # Verify native Qdrant Prefetch (dense + sparse) + FusionQuery(Fusion.RRF)
        assert len(observed_calls) == 1
        call_kwargs = observed_calls[0]["kwargs"]
        assert call_kwargs["collection_name"] == "compliance_bge_m3"
        assert isinstance(call_kwargs["query"], FusionQuery)
        assert call_kwargs["query"].fusion == Fusion.RRF
        prefetches = call_kwargs["prefetch"]
        assert isinstance(prefetches, list)
        assert len(prefetches) == 2
        assert all(isinstance(p, Prefetch) for p in prefetches)
        assert {p.using for p in prefetches} == {"dense", "sparse"}

        primary = [c for c in bundle.clauses if c.via_xref_from is None]
        assert len(primary) <= 5
        assert any(c.section_id == "D13-4-7" for c in primary)
        d13_clause = next(c for c in primary if c.section_id == "D13-4-7")
        assert isinstance(d13_clause, RetrievedClause)
        assert d13_clause.authority == Authority.CBSA
        assert d13_clause.parent_text
        assert d13_clause.text.startswith("[CBSA | CBSA-D13-4-7")

        # Parent text must match the persisted ParentSectionRow
        async with db_session_factory() as session:
            parent_row = (
                await session.execute(
                    select(ParentSectionRow).where(
                        ParentSectionRow.corpus_snapshot_id == "snap-v1",
                        ParentSectionRow.doc_id == d13_clause.doc_id,
                        ParentSectionRow.section_id == d13_clause.section_id,
                    )
                )
            ).scalar_one()
            assert d13_clause.parent_text == parent_row.markdown_text

        # Deduplicated by (doc_id, section_id)
        keys = [(c.doc_id, c.section_id) for c in bundle.clauses]
        assert len(keys) == len(set(keys))

        await qdrant.close()

    async def test_5_2_a_2_hit_expands_1_hop_gep45_sec_3(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        indexer, adapter = await _build_seeded_indexer(db_session_factory, qdrant)
        await indexer.ingest_snapshot(
            snapshot_label="v1-baseline",
            profiles=[adapter],
            snapshot_id="snap-v1",
        )

        retriever = HybridRetriever(
            qdrant=qdrant,
            model_port=adapter,
            session_factory=db_session_factory,
        )
        bundle = await retriever.retrieve(
            query="5-2.A.2 Information Security Systems symmetric key exceeding 56 bits",
            corpus_snapshot_id="snap-v1",
            top_k=4,
            authority_filter=[Authority.GAC],
        )

        primary = [c for c in bundle.clauses if c.via_xref_from is None]
        seed = next((c for c in primary if c.section_id == "5-2.A.2"), None)
        assert seed is not None, (
            f"Expected 5-2.A.2 in primary hits, got {[c.section_id for c in primary]}"
        )

        gep45 = next((c for c in bundle.clauses if c.section_id == "GEP-45-Sec-3"), None)
        assert gep45 is not None, "Expected 1-hop expansion of GEP-45-Sec-3 from 5-2.A.2"
        assert gep45.doc_id == "GAC-GEP-45"
        assert gep45.authority == Authority.GAC
        assert gep45.via_xref_from == "5-2.A.2"
        assert gep45.chunk_id.startswith("xref:")
        assert gep45.text == gep45.parent_text
        assert "DE" in gep45.parent_text
        assert gep45.score == pytest.approx(seed.score * 0.85)

        await qdrant.close()

    async def test_1_hop_xref_fallback_by_target_ref_when_ids_unset(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        indexer, adapter = await _build_seeded_indexer(db_session_factory, qdrant)
        await indexer.ingest_snapshot(
            snapshot_label="v1-fallback-xref",
            profiles=[adapter],
            snapshot_id="snap-v1",
        )

        # Simulate an edge with NULL target_doc_id/target_section_id, relying on target_ref
        async with db_session_factory() as session, session.begin():
            edges = (
                await session.execute(
                    select(CitationEdgeRow).where(
                        CitationEdgeRow.corpus_snapshot_id == "snap-v1",
                        CitationEdgeRow.source_section_id == "5-2.A.2",
                        CitationEdgeRow.target_ref == "GEP-45",
                    )
                )
            ).scalars().all()
            assert edges
            for edge in edges:
                edge.target_doc_id = None
                edge.target_section_id = None

        retriever = HybridRetriever(
            qdrant=qdrant,
            model_port=adapter,
            session_factory=db_session_factory,
        )
        bundle = await retriever.retrieve(
            query="5-2.A.2 Information Security Systems symmetric key exceeding 56 bits",
            corpus_snapshot_id="snap-v1",
            top_k=4,
            authority_filter=[Authority.GAC],
        )

        gep45 = next((c for c in bundle.clauses if c.section_id == "GEP-45-Sec-3"), None)
        assert gep45 is not None
        assert gep45.via_xref_from == "5-2.A.2"

        await qdrant.close()


class TestHybridRetrieverIsolationFilteringAndEmptyCases:
    async def test_corpus_snapshot_isolation_v1_vs_v2(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        indexer, adapter = await _build_seeded_indexer(db_session_factory, qdrant)

        await indexer.ingest_snapshot(
            snapshot_label="v1-baseline",
            profiles=[adapter],
            snapshot_id="snap-v1",
        )
        patched_md = (
            "GEP-45 Amendment v2: Germany (DE) is removed from General Export Permit No. 45 "
            "eligibility. Eligible countries: AU, FR, GB, JP, KR, US."
        )
        await indexer.ingest_snapshot(
            snapshot_label="v2-drift",
            profiles=[adapter],
            snapshot_id="snap-v2",
            patch_markdown=("GAC-GEP-45", "GEP-45-Sec-3", patched_md),
        )

        retriever = HybridRetriever(
            qdrant=qdrant,
            model_port=adapter,
            session_factory=db_session_factory,
        )

        v1_bundle = await retriever.retrieve(
            query="5-2.A.2 Information Security Systems symmetric key exceeding 56 bits",
            corpus_snapshot_id="snap-v1",
            top_k=6,
            authority_filter=[Authority.GAC],
        )
        v2_bundle = await retriever.retrieve(
            query="5-2.A.2 Information Security Systems symmetric key exceeding 56 bits",
            corpus_snapshot_id="snap-v2",
            top_k=6,
            authority_filter=[Authority.GAC],
        )

        v1_gep45 = next(c for c in v1_bundle.clauses if c.section_id == "GEP-45-Sec-3")
        v2_gep45 = next(c for c in v2_bundle.clauses if c.section_id == "GEP-45-Sec-3")

        assert "Germany (DE) is removed" not in v1_gep45.parent_text
        assert "DE" in v1_gep45.parent_text
        assert "Germany (DE) is removed" in v2_gep45.parent_text

        # Querying for the v2-only text under snap-v1 must never bleed snap-v2 points
        v1_leak_check = await retriever.retrieve(
            query="GEP-45 Amendment v2 Germany DE is removed",
            corpus_snapshot_id="snap-v1",
            top_k=6,
        )
        assert all("Germany (DE) is removed" not in c.text for c in v1_leak_check.clauses)
        assert all("Germany (DE) is removed" not in c.parent_text for c in v1_leak_check.clauses)

        # Non-existent snapshot returns empty RetrievalBundle
        missing_bundle = await retriever.retrieve(
            query="GEP-45",
            corpus_snapshot_id="snap-does-not-exist",
            top_k=6,
        )
        assert missing_bundle.clauses == []

        await qdrant.close()

    async def test_authority_filtering(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        indexer, adapter = await _build_seeded_indexer(db_session_factory, qdrant)
        await indexer.ingest_snapshot(
            snapshot_label="v1-baseline",
            profiles=[adapter],
            snapshot_id="snap-v1",
        )

        retriever = HybridRetriever(
            qdrant=qdrant,
            model_port=adapter,
            session_factory=db_session_factory,
        )

        cbsa_bundle = await retriever.retrieve(
            query="customs valuation invoice origin export permit cryptography",
            corpus_snapshot_id="snap-v1",
            top_k=6,
            authority_filter=[Authority.CBSA],
        )
        cbsa_primary = [c for c in cbsa_bundle.clauses if c.via_xref_from is None]
        assert cbsa_primary
        assert all(c.authority == Authority.CBSA for c in cbsa_primary)

        gac_bundle = await retriever.retrieve(
            query="customs valuation invoice origin export permit cryptography",
            corpus_snapshot_id="snap-v1",
            top_k=6,
            authority_filter=[Authority.GAC],
        )
        gac_primary = [c for c in gac_bundle.clauses if c.via_xref_from is None]
        assert gac_primary
        assert all(c.authority == Authority.GAC for c in gac_primary)

        cusma_bundle = await retriever.retrieve(
            query="certification of origin minimum data elements Annex 5-A",
            corpus_snapshot_id="snap-v1",
            top_k=6,
            authority_filter=[Authority.CUSMA],
        )
        cusma_primary = [c for c in cusma_bundle.clauses if c.via_xref_from is None]
        assert cusma_primary
        assert all(c.authority == Authority.CUSMA for c in cusma_primary)

        empty_auth_bundle = await retriever.retrieve(
            query="GEP-45",
            corpus_snapshot_id="snap-v1",
            top_k=6,
            authority_filter=[],
        )
        assert empty_auth_bundle.clauses == []

        await qdrant.close()

    async def test_empty_or_missing_collection_returns_empty_bundle(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        qdrant = AsyncQdrantClient(":memory:")
        adapter = DeterministicFakeRetrievalAdapter(RetrievalProfile.BGE_M3)
        retriever = HybridRetriever(
            qdrant=qdrant,
            model_port=adapter,
            session_factory=db_session_factory,
        )

        # Missing collection
        bundle_missing = await retriever.retrieve(
            query="5-2.A.2 cryptography",
            corpus_snapshot_id="snap-v1",
            top_k=6,
        )
        assert isinstance(bundle_missing, RetrievalBundle)
        assert bundle_missing.clauses == []
        assert bundle_missing.profile == RetrievalProfile.BGE_M3
        assert bundle_missing.corpus_snapshot_id == "snap-v1"
        assert bundle_missing.rerank_ms == 0.0

        # Existing but empty collection
        await qdrant.create_collection(
            collection_name=adapter.collection_name,
            vectors_config={"dense": VectorParams(size=1024, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )
        bundle_empty = await retriever.retrieve(
            query="5-2.A.2 cryptography",
            corpus_snapshot_id="snap-v1",
            top_k=6,
        )
        assert bundle_empty.clauses == []
        assert bundle_empty.rerank_ms == 0.0

        await qdrant.close()
