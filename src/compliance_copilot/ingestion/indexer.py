"""Dual indexer writing hybrid vectors to Qdrant and metadata/graph edges to PostgreSQL."""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.db.models import (
    CitationEdgeRow,
    CorpusSnapshotRow,
    ParentSectionRow,
    RegulatoryDocumentRow,
)
from compliance_copilot.ingestion.chunker import (
    HierarchicalChunker,
    ParentSectionRecord,
    RegulatoryChunk,
)
from compliance_copilot.ingestion.corpus_fetcher import CorpusFetcher, FetchedCorpusDoc
from compliance_copilot.ingestion.parser import DoclingParser, ParsedDocument
from compliance_copilot.ingestion.xref import CitationEdgeRecord, extract_cross_references
from compliance_copilot.ports.retrieval_models import EmbeddingRerankPort

_QDRANT_POINT_NS = uuid.UUID("a4b82e12-5592-48e0-9f1a-89d76d2140a2")
_DB_ID_NS = uuid.UUID("c11b02f1-8b42-4d30-a11c-092341b69c84")
_EMBED_BATCH_SIZE = 32
_DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "data" / "corpus_manifest.yaml"


class CorpusSnapshotSummary(BaseModel):
    corpus_snapshot_id: str
    snapshot_hash: str
    document_count: int
    parent_count: int
    chunk_count: int
    edge_count: int
    collections_indexed: list[str]


def _db_doc_pk(snapshot_id: str, doc_id: str) -> str:
    candidate = f"{snapshot_id}::{doc_id}"
    if len(candidate) <= 64:
        return candidate
    return str(uuid.uuid5(_DB_ID_NS, candidate))


def _db_parent_pk(snapshot_id: str, doc_id: str, section_id: str) -> str:
    candidate = f"{snapshot_id}::{doc_id}::{section_id}"
    if len(candidate) <= 128:
        return candidate
    return str(uuid.uuid5(_DB_ID_NS, candidate))


def _resolve_edge_target(
    edge: CitationEdgeRecord,
    sections_by_doc: dict[str, dict[str, ParentSectionRecord]],
    primary_by_doc: dict[str, ParentSectionRecord],
    sections_by_id: dict[str, list[ParentSectionRecord]],
) -> tuple[str | None, str | None]:
    ref = edge.target_ref

    # GEP-XX -> e.g. GEP-45 -> ("GAC-GEP-45", "GEP-45-Sec-3")
    gep_match = re.fullmatch(r"GEP-(\d+)", ref)
    if gep_match:
        target_doc = f"GAC-GEP-{gep_match.group(1)}"
        doc_secs = sections_by_doc.get(target_doc)
        if doc_secs:
            if f"GEP-{gep_match.group(1)}-Sec-3" in doc_secs:
                return target_doc, f"GEP-{gep_match.group(1)}-Sec-3"
            primary = primary_by_doc.get(target_doc)
            if primary is not None:
                return target_doc, primary.section_id

    # CBSA D-Memo -> e.g. D13-11-6 -> ("CBSA-D13-11-6", "D13-11-6")
    if re.fullmatch(r"D\d+-\d+-\d+", ref):
        target_doc = f"CBSA-{ref}"
        doc_secs = sections_by_doc.get(target_doc)
        if doc_secs:
            if ref in doc_secs:
                return target_doc, ref
            primary = primary_by_doc.get(target_doc)
            if primary is not None:
                return target_doc, primary.section_id
        matches = sections_by_id.get(ref)
        if matches:
            return matches[0].doc_id, matches[0].section_id

    # Annex N-X -> e.g. Annex 5-A -> ("CUSMA-5A", "CUSMA-5A")
    annex_match = re.fullmatch(r"Annex\s+(\d+)-([A-Z])", ref)
    if annex_match:
        target_doc = f"CUSMA-{annex_match.group(1)}{annex_match.group(2)}"
        primary = primary_by_doc.get(target_doc)
        if primary is not None:
            return target_doc, primary.section_id

    # Item 5400 -> ("GAC-ITEM-5400", "GAC-ITEM-5400")
    item_match = re.fullmatch(r"Item\s+(\d+)", ref)
    if item_match:
        target_doc = f"GAC-ITEM-{item_match.group(1)}"
        primary = primary_by_doc.get(target_doc)
        if primary is not None:
            return target_doc, primary.section_id

    # Note N -> matching note section within the same doc_id
    note_match = re.fullmatch(r"Note\s+(\d+)", ref)
    if note_match:
        same_doc_secs = sections_by_doc.get(edge.source_doc_id, {})
        for candidate_id in (f"Note-{note_match.group(1)}", f"Note {note_match.group(1)}"):
            if candidate_id in same_doc_secs:
                return edge.source_doc_id, candidate_id
        for sec in same_doc_secs.values():
            if sec.section_id != edge.source_section_id and ref in sec.markdown_text:
                return edge.source_doc_id, sec.section_id

    # Section N(.M)* -> matching section in same doc_id
    sec_match = re.fullmatch(r"Section\s+(\d+(?:\.\d+)*)", ref)
    if sec_match:
        same_doc_secs = sections_by_doc.get(edge.source_doc_id, {})
        sec_num = sec_match.group(1)
        for sec in same_doc_secs.values():
            if sec.section_id.endswith(f"-Sec-{sec_num}") or sec.section_id == sec_num:
                return edge.source_doc_id, sec.section_id

    return None, None


class CorpusIndexer:
    """Orchestrates corpus fetch, parse, chunk, xref extraction, Qdrant upsert & Postgres commit."""

    def __init__(
        self,
        fetcher: CorpusFetcher,
        parser: DoclingParser,
        chunker: HierarchicalChunker,
        qdrant: AsyncQdrantClient,
        session_factory: async_sessionmaker[AsyncSession],
        manifest_path: Path | None = None,
    ) -> None:
        self._fetcher = fetcher
        self._parser = parser
        self._chunker = chunker
        self._qdrant = qdrant
        self._session_factory = session_factory
        self._manifest_path = manifest_path or _DEFAULT_MANIFEST_PATH

    async def _ensure_collection(self, collection_name: str) -> None:
        existing = {col.name for col in (await self._qdrant.get_collections()).collections}
        if collection_name in existing:
            return
        await self._qdrant.create_collection(
            collection_name=collection_name,
            vectors_config={"dense": VectorParams(size=1024, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )

    async def ingest_snapshot(
        self,
        snapshot_label: str,
        profiles: Sequence[EmbeddingRerankPort],
        snapshot_id: str | None = None,
        patch_markdown: tuple[str, str, str] | None = None,
    ) -> CorpusSnapshotSummary:
        """Ingest a full corpus snapshot across Qdrant retrieval profiles and PostgreSQL."""
        if not profiles:
            raise ValueError("At least one EmbeddingRerankPort profile must be provided.")

        resolved_snapshot_id = snapshot_id or f"snap-{uuid.uuid4().hex[:12]}"
        fetched_docs: list[FetchedCorpusDoc] = await self._fetcher.fetch_all(
            self._manifest_path,
            snapshot_id=resolved_snapshot_id,
        )

        parsed_docs: list[ParsedDocument] = []
        fetched_by_doc_id: dict[str, FetchedCorpusDoc] = {}
        for fdoc in fetched_docs:
            fetched_by_doc_id[fdoc.doc_id] = fdoc
            pdoc = self._parser.parse_bytes(
                doc_id=fdoc.doc_id,
                authority=fdoc.authority,
                filename=fdoc.filename,
                raw=fdoc.raw_bytes,
                title=fdoc.title,
            )
            parsed_docs.append(pdoc)

        if patch_markdown is not None:
            patch_doc_id, patch_section_id, patched_md = patch_markdown
            patched_applied = False
            for pdoc in parsed_docs:
                if pdoc.doc_id != patch_doc_id:
                    continue
                for sec in pdoc.sections:
                    if sec.section_id == patch_section_id:
                        sec.markdown = patched_md
                        patched_applied = True
                if patched_applied:
                    digest_src = "\n".join(s.markdown for s in pdoc.sections).encode("utf-8")
                    pdoc.sha256 = hashlib.sha256(digest_src).hexdigest()
                    break
            if not patched_applied:
                raise ValueError(
                    f"patch_markdown target ({patch_doc_id!r}, {patch_section_id!r}) not found."
                )

        all_parents: list[ParentSectionRecord] = []
        all_chunks: list[RegulatoryChunk] = []
        for pdoc in parsed_docs:
            chunked = self._chunker.chunk(pdoc)
            all_parents.extend(chunked.parents)
            all_chunks.extend(chunked.chunks)

        # Build parent index for cross-reference resolution
        sections_by_doc: dict[str, dict[str, ParentSectionRecord]] = {}
        primary_by_doc: dict[str, ParentSectionRecord] = {}
        sections_by_id: dict[str, list[ParentSectionRecord]] = {}
        for parent in all_parents:
            sections_by_doc.setdefault(parent.doc_id, {})[parent.section_id] = parent
            primary_by_doc.setdefault(parent.doc_id, parent)
            sections_by_id.setdefault(parent.section_id, []).append(parent)

        resolved_edges: list[CitationEdgeRecord] = []
        for parent in all_parents:
            for edge in extract_cross_references(parent):
                target_doc_id, target_section_id = _resolve_edge_target(
                    edge=edge,
                    sections_by_doc=sections_by_doc,
                    primary_by_doc=primary_by_doc,
                    sections_by_id=sections_by_id,
                )
                resolved_edges.append(
                    edge.model_copy(
                        update={
                            "target_doc_id": target_doc_id,
                            "target_section_id": target_section_id,
                        }
                    )
                )

        snapshot_digest_input = "|".join(sorted(f"{d.doc_id}:{d.sha256}" for d in parsed_docs))
        snapshot_hash = hashlib.sha256(snapshot_digest_input.encode("utf-8")).hexdigest()

        # Index into Qdrant for every requested RetrievalProfile
        collections_indexed: list[str] = []
        for port in profiles:
            col_name = port.collection_name
            await self._ensure_collection(col_name)

            for start in range(0, len(all_chunks), _EMBED_BATCH_SIZE):
                batch = all_chunks[start : start + _EMBED_BATCH_SIZE]
                vectors = await port.embed_documents([c.contextual_text for c in batch])
                points: list[PointStruct] = []
                for chunk, vec in zip(batch, vectors, strict=True):
                    point_id = str(
                        uuid.uuid5(_QDRANT_POINT_NS, f"{resolved_snapshot_id}:{chunk.chunk_id}")
                    )
                    db_parent_id = _db_parent_pk(
                        resolved_snapshot_id, chunk.doc_id, chunk.section_id
                    )
                    points.append(
                        PointStruct(
                            id=point_id,
                            vector={
                                "dense": vec.dense,
                                "sparse": SparseVector(
                                    indices=vec.sparse_indices,
                                    values=vec.sparse_values,
                                ),
                            },
                            payload={
                                "chunk_id": chunk.chunk_id,
                                "corpus_snapshot_id": resolved_snapshot_id,
                                "doc_id": chunk.doc_id,
                                "authority": chunk.authority.value,
                                "section_id": chunk.section_id,
                                "heading_path": chunk.heading_path,
                                "page_start": chunk.page_start,
                                "page_end": chunk.page_end,
                                "text": chunk.contextual_text,
                                "raw_text": chunk.raw_text,
                                "parent_id": db_parent_id,
                            },
                        )
                    )
                if points:
                    await self._qdrant.upsert(collection_name=col_name, points=points)
            collections_indexed.append(col_name)

        primary_profile = profiles[0].profile.value
        now = datetime.now(UTC)

        async with self._session_factory() as session, session.begin():
            await session.execute(
                delete(CorpusSnapshotRow).where(CorpusSnapshotRow.id == resolved_snapshot_id)
            )
            await session.execute(
                update(CorpusSnapshotRow)
                .where(CorpusSnapshotRow.retrieval_profile == primary_profile)
                .values(is_active=False)
            )
            session.add(
                CorpusSnapshotRow(
                    id=resolved_snapshot_id,
                    snapshot_label=snapshot_label,
                    snapshot_hash=snapshot_hash,
                    retrieval_profile=primary_profile,
                    document_count=len(parsed_docs),
                    chunk_count=len(all_chunks),
                    is_active=True,
                    created_at=now,
                )
            )

            for pdoc in parsed_docs:
                fdoc = fetched_by_doc_id[pdoc.doc_id]
                reg_doc_pk = _db_doc_pk(resolved_snapshot_id, pdoc.doc_id)
                session.add(
                    RegulatoryDocumentRow(
                        id=reg_doc_pk,
                        corpus_snapshot_id=resolved_snapshot_id,
                        doc_id=pdoc.doc_id,
                        authority=pdoc.authority.value,
                        title=fdoc.title,
                        source_url=fdoc.source_url,
                        raw_object_key=fdoc.object_key,
                        sha256=pdoc.sha256,
                        version_tag=fdoc.version_tag,
                        created_at=now,
                    )
                )

            for parent in all_parents:
                reg_doc_pk = _db_doc_pk(resolved_snapshot_id, parent.doc_id)
                parent_pk = _db_parent_pk(
                    resolved_snapshot_id, parent.doc_id, parent.section_id
                )
                session.add(
                    ParentSectionRow(
                        id=parent_pk,
                        corpus_snapshot_id=resolved_snapshot_id,
                        regulatory_document_id=reg_doc_pk,
                        doc_id=parent.doc_id,
                        authority=parent.authority.value,
                        section_id=parent.section_id,
                        heading_path=parent.heading_path,
                        page_start=parent.page_start,
                        page_end=parent.page_end,
                        markdown_text=parent.markdown_text,
                    )
                )

            for edge in resolved_edges:
                session.add(
                    CitationEdgeRow(
                        corpus_snapshot_id=resolved_snapshot_id,
                        source_doc_id=edge.source_doc_id,
                        source_section_id=edge.source_section_id,
                        target_ref=edge.target_ref,
                        target_doc_id=edge.target_doc_id,
                        target_section_id=edge.target_section_id,
                        edge_type=edge.edge_type,
                    )
                )

        return CorpusSnapshotSummary(
            corpus_snapshot_id=resolved_snapshot_id,
            snapshot_hash=snapshot_hash,
            document_count=len(parsed_docs),
            parent_count=len(all_parents),
            chunk_count=len(all_chunks),
            edge_count=len(resolved_edges),
            collections_indexed=collections_indexed,
        )
