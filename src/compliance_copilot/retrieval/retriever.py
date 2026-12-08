"""Native Qdrant Dense+Sparse RRF HybridRetriever with 1-hop Postgres xref expansion."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Condition,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    Prefetch,
    SparseVector,
)
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.db.models import CitationEdgeRow, ParentSectionRow
from compliance_copilot.domain.models import Authority, RetrievalProfile
from compliance_copilot.ports.retrieval_models import EmbeddingRerankPort, RankedCandidate


class RetrievedClause(BaseModel):
    """Hydrated regulatory clause returned by HybridRetriever."""

    chunk_id: str
    doc_id: str
    authority: Authority
    section_id: str
    heading_path: list[str]
    page_start: int
    text: str
    parent_text: str
    score: float
    via_xref_from: str | None = None


class RetrievalBundle(BaseModel):
    """Full retrieval + rerank + 1-hop citation-expanded result bundle."""

    query: str
    profile: RetrievalProfile
    corpus_snapshot_id: str
    clauses: list[RetrievedClause]
    retrieve_ms: float
    rerank_ms: float


def _resolve_target_parent(
    edge: CitationEdgeRow,
    parents_by_doc_sec: dict[tuple[str, str], ParentSectionRow],
    parents_by_doc: dict[str, list[ParentSectionRow]],
    parents_by_sec: dict[str, list[ParentSectionRow]],
) -> ParentSectionRow | None:
    """Resolve a CitationEdgeRow to a ParentSectionRow using resolved IDs or target_ref fallback."""
    if edge.target_doc_id and edge.target_section_id:
        direct = parents_by_doc_sec.get((edge.target_doc_id, edge.target_section_id))
        if direct is not None:
            return direct

    ref = edge.target_ref.strip()
    if not ref:
        return None

    gep_match = re.fullmatch(r"GEP-(\d+)", ref)
    if gep_match:
        target_doc = f"GAC-GEP-{gep_match.group(1)}"
        preferred = parents_by_doc_sec.get((target_doc, f"GEP-{gep_match.group(1)}-Sec-3"))
        if preferred is not None:
            return preferred
        doc_rows = parents_by_doc.get(target_doc)
        if doc_rows:
            return doc_rows[0]

    if re.fullmatch(r"D\d+-\d+-\d+", ref):
        target_doc = f"CBSA-{ref}"
        preferred = parents_by_doc_sec.get((target_doc, ref))
        if preferred is not None:
            return preferred
        doc_rows = parents_by_doc.get(target_doc)
        if doc_rows:
            return doc_rows[0]
        sec_rows = parents_by_sec.get(ref)
        if sec_rows:
            return sec_rows[0]

    annex_match = re.fullmatch(r"Annex\s+(\d+)-([A-Z])", ref)
    if annex_match:
        target_doc = f"CUSMA-{annex_match.group(1)}{annex_match.group(2)}"
        doc_rows = parents_by_doc.get(target_doc)
        if doc_rows:
            return doc_rows[0]

    item_match = re.fullmatch(r"Item\s+(\d+)", ref)
    if item_match:
        target_doc = f"GAC-ITEM-{item_match.group(1)}"
        doc_rows = parents_by_doc.get(target_doc)
        if doc_rows:
            return doc_rows[0]

    note_match = re.fullmatch(r"Note\s+(\d+)", ref)
    if note_match:
        for cand_id in (f"Note-{note_match.group(1)}", f"Note {note_match.group(1)}"):
            found = parents_by_doc_sec.get((edge.source_doc_id, cand_id))
            if found is not None:
                return found

    sec_match = re.fullmatch(r"Section\s+(\d+(?:\.\d+)*)", ref)
    if sec_match:
        sec_num = sec_match.group(1)
        for row in parents_by_doc.get(edge.source_doc_id, []):
            if row.section_id == sec_num or row.section_id.endswith(f"-Sec-{sec_num}"):
                return row

    # Generic direct section_id or doc_id match
    same_doc = parents_by_doc_sec.get((edge.source_doc_id, ref))
    if same_doc is not None:
        return same_doc
    sec_rows = parents_by_sec.get(ref)
    if sec_rows:
        return sec_rows[0]
    doc_rows = parents_by_doc.get(ref)
    if doc_rows:
        return doc_rows[0]

    return None


class HybridRetriever:
    """Performs native Qdrant Dense+Sparse RRF fusion, reranking, and 1-hop xref expansion."""

    def __init__(
        self,
        qdrant: AsyncQdrantClient,
        model_port: EmbeddingRerankPort,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self.qdrant = qdrant
        self.model_port = model_port
        self.session_factory = session_factory

    def _empty_bundle(
        self,
        query: str,
        corpus_snapshot_id: str,
        retrieve_ms: float = 0.0,
        rerank_ms: float = 0.0,
    ) -> RetrievalBundle:
        return RetrievalBundle(
            query=query,
            profile=self.model_port.profile,
            corpus_snapshot_id=corpus_snapshot_id,
            clauses=[],
            retrieve_ms=retrieve_ms,
            rerank_ms=rerank_ms,
        )

    async def retrieve(
        self,
        query: str,
        corpus_snapshot_id: str,
        top_k: int = 6,
        authority_filter: Sequence[Authority] | None = None,
        prefetch_limit: int = 24,
    ) -> RetrievalBundle:
        """Retrieve hybrid RRF candidates, rerank, hydrate parents, and expand 1-hop xrefs."""
        if top_k <= 0 or not query.strip():
            return self._empty_bundle(query, corpus_snapshot_id)

        if authority_filter is not None and len(authority_filter) == 0:
            return self._empty_bundle(query, corpus_snapshot_id)

        collection_name = self.model_port.collection_name
        t_retrieve_start = time.perf_counter()

        if not await self.qdrant.collection_exists(collection_name):
            retrieve_ms = (time.perf_counter() - t_retrieve_start) * 1000.0
            return self._empty_bundle(query, corpus_snapshot_id, retrieve_ms=retrieve_ms)

        qvec = await self.model_port.embed_query(query)

        must_conditions: list[Condition] = [
            FieldCondition(
                key="corpus_snapshot_id",
                match=MatchValue(value=corpus_snapshot_id),
            )
        ]
        if authority_filter:
            must_conditions.append(
                FieldCondition(
                    key="authority",
                    match=MatchAny(any=[auth.value for auth in authority_filter]),
                )
            )
        qdrant_filter = Filter(must=must_conditions)

        prefetches = [
            Prefetch(
                query=qvec.dense,
                using="dense",
                filter=qdrant_filter,
                limit=prefetch_limit,
            ),
            Prefetch(
                query=SparseVector(
                    indices=qvec.sparse_indices,
                    values=qvec.sparse_values,
                ),
                using="sparse",
                filter=qdrant_filter,
                limit=prefetch_limit,
            ),
        ]

        response = await self.qdrant.query_points(
            collection_name=collection_name,
            prefetch=prefetches,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=max(prefetch_limit, top_k * 2),
            with_payload=True,
        )
        retrieve_ms = (time.perf_counter() - t_retrieve_start) * 1000.0

        points = response.points
        if not points:
            return self._empty_bundle(query, corpus_snapshot_id, retrieve_ms=retrieve_ms)

        candidates: list[RankedCandidate] = []
        for pt in points:
            payload: dict[str, Any] = dict(pt.payload or {})
            chunk_id = str(payload.get("chunk_id") or pt.id)
            text = str(payload.get("text") or "")
            candidates.append(
                RankedCandidate(
                    chunk_id=chunk_id,
                    score=float(pt.score),
                    text=text,
                    payload=payload,
                )
            )

        t_rerank_start = time.perf_counter()
        reranked = await self.model_port.rerank(query, candidates, top_n=top_k)
        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0

        if not reranked:
            return self._empty_bundle(
                query, corpus_snapshot_id, retrieve_ms=retrieve_ms, rerank_ms=rerank_ms
            )

        # Hydrate parent sections and expand 1-hop citation edges from PostgreSQL
        primary_parent_ids = {
            str(c.payload["parent_id"]) for c in reranked if c.payload.get("parent_id")
        }
        primary_doc_ids = {str(c.payload["doc_id"]) for c in reranked if c.payload.get("doc_id")}

        parents_by_id: dict[str, ParentSectionRow] = {}
        parents_by_doc_sec: dict[tuple[str, str], ParentSectionRow] = {}
        parents_by_doc: dict[str, list[ParentSectionRow]] = {}
        parents_by_sec: dict[str, list[ParentSectionRow]] = {}
        edges_by_source: dict[tuple[str, str], list[CitationEdgeRow]] = {}

        async with self.session_factory() as session:
            # 1. Fetch parent sections for primary hits
            parent_filters = []
            if primary_parent_ids:
                parent_filters.append(ParentSectionRow.id.in_(primary_parent_ids))
            if primary_doc_ids:
                parent_filters.append(ParentSectionRow.doc_id.in_(primary_doc_ids))

            if parent_filters:
                primary_parent_rows = (
                    await session.execute(
                        select(ParentSectionRow).where(
                            ParentSectionRow.corpus_snapshot_id == corpus_snapshot_id,
                            or_(*parent_filters),
                        )
                    )
                ).scalars().all()
                for row in primary_parent_rows:
                    parents_by_id[row.id] = row
                    parents_by_doc_sec[(row.doc_id, row.section_id)] = row
                    parents_by_doc.setdefault(row.doc_id, []).append(row)
                    parents_by_sec.setdefault(row.section_id, []).append(row)

            # 2. Fetch outgoing citation edges for primary hits
            if primary_doc_ids:
                edge_rows = (
                    await session.execute(
                        select(CitationEdgeRow)
                        .where(
                            CitationEdgeRow.corpus_snapshot_id == corpus_snapshot_id,
                            CitationEdgeRow.source_doc_id.in_(primary_doc_ids),
                        )
                        .order_by(CitationEdgeRow.id.asc())
                    )
                ).scalars().all()
                for edge in edge_rows:
                    edges_by_source.setdefault(
                        (edge.source_doc_id, edge.source_section_id), []
                    ).append(edge)

            # 3. Fetch target parent sections for 1-hop expansion
            relevant_edges: list[CitationEdgeRow] = []
            for cand in reranked:
                doc_id = str(cand.payload.get("doc_id", ""))
                section_id = str(cand.payload.get("section_id", ""))
                relevant_edges.extend(edges_by_source.get((doc_id, section_id), []))

            if relevant_edges:
                has_unresolved = any(
                    not (e.target_doc_id and e.target_section_id) for e in relevant_edges
                )
                if has_unresolved:
                    target_parent_rows = (
                        await session.execute(
                            select(ParentSectionRow).where(
                                ParentSectionRow.corpus_snapshot_id == corpus_snapshot_id
                            )
                        )
                    ).scalars().all()
                else:
                    target_doc_ids = {
                        e.target_doc_id for e in relevant_edges if e.target_doc_id is not None
                    }
                    target_parent_rows = (
                        (
                            await session.execute(
                                select(ParentSectionRow).where(
                                    ParentSectionRow.corpus_snapshot_id == corpus_snapshot_id,
                                    ParentSectionRow.doc_id.in_(target_doc_ids),
                                )
                            )
                        )
                        .scalars()
                        .all()
                        if target_doc_ids
                        else []
                    )

                for row in target_parent_rows:
                    if row.id not in parents_by_id:
                        parents_by_id[row.id] = row
                        parents_by_doc_sec[(row.doc_id, row.section_id)] = row
                        parents_by_doc.setdefault(row.doc_id, []).append(row)
                        parents_by_sec.setdefault(row.section_id, []).append(row)

        # Build deduplicated primary clauses
        primary_clauses: list[RetrievedClause] = []
        seen_sections: set[tuple[str, str]] = set()

        for cand in reranked:
            payload = cand.payload
            doc_id = str(payload.get("doc_id", ""))
            section_id = str(payload.get("section_id", ""))
            authority_raw = str(payload.get("authority", ""))
            if not doc_id or not section_id or not authority_raw:
                continue

            key = (doc_id, section_id)
            if key in seen_sections:
                continue
            seen_sections.add(key)

            parent_id = str(payload.get("parent_id", ""))
            parent_row = parents_by_id.get(parent_id) or parents_by_doc_sec.get(key)
            parent_text = (
                parent_row.markdown_text
                if parent_row is not None
                else str(payload.get("raw_text") or cand.text)
            )
            heading_raw = payload.get("heading_path")
            heading_path = (
                [str(h) for h in heading_raw] if isinstance(heading_raw, list) else []
            )
            page_start = int(payload.get("page_start", 1))

            primary_clauses.append(
                RetrievedClause(
                    chunk_id=cand.chunk_id,
                    doc_id=doc_id,
                    authority=Authority(authority_raw),
                    section_id=section_id,
                    heading_path=heading_path,
                    page_start=page_start,
                    text=cand.text,
                    parent_text=parent_text,
                    score=cand.score,
                    via_xref_from=None,
                )
            )

        # Deterministic 1-hop cross-reference expansion
        xref_clauses: list[RetrievedClause] = []
        for seed in primary_clauses:
            for edge in edges_by_source.get((seed.doc_id, seed.section_id), []):
                target_parent = _resolve_target_parent(
                    edge=edge,
                    parents_by_doc_sec=parents_by_doc_sec,
                    parents_by_doc=parents_by_doc,
                    parents_by_sec=parents_by_sec,
                )
                if target_parent is None:
                    continue
                target_key = (target_parent.doc_id, target_parent.section_id)
                if target_key in seen_sections:
                    continue
                seen_sections.add(target_key)
                xref_clauses.append(
                    RetrievedClause(
                        chunk_id=f"xref:{target_parent.id}",
                        doc_id=target_parent.doc_id,
                        authority=Authority(target_parent.authority),
                        section_id=target_parent.section_id,
                        heading_path=list(target_parent.heading_path),
                        page_start=target_parent.page_start,
                        text=target_parent.markdown_text,
                        parent_text=target_parent.markdown_text,
                        score=seed.score * 0.85,
                        via_xref_from=seed.section_id,
                    )
                )

        return RetrievalBundle(
            query=query,
            profile=self.model_port.profile,
            corpus_snapshot_id=corpus_snapshot_id,
            clauses=[*primary_clauses, *xref_clauses],
            retrieve_ms=retrieve_ms,
            rerank_ms=rerank_ms,
        )
