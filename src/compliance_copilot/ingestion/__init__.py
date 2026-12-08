"""Corpus acquisition, Docling parsing, offline chunking, cross-ref extraction & indexing."""

from compliance_copilot.ingestion.chunker import (
    ChunkingOutput,
    HierarchicalChunker,
    ParentSectionRecord,
    RegulatoryChunk,
)
from compliance_copilot.ingestion.corpus_fetcher import CorpusFetcher, FetchedCorpusDoc
from compliance_copilot.ingestion.indexer import CorpusIndexer, CorpusSnapshotSummary
from compliance_copilot.ingestion.parser import DoclingParser, ParsedDocument, ParsedSection
from compliance_copilot.ingestion.xref import CitationEdgeRecord, extract_cross_references

__all__ = [
    "ChunkingOutput",
    "CitationEdgeRecord",
    "CorpusFetcher",
    "CorpusIndexer",
    "CorpusSnapshotSummary",
    "DoclingParser",
    "FetchedCorpusDoc",
    "HierarchicalChunker",
    "ParentSectionRecord",
    "ParsedDocument",
    "ParsedSection",
    "RegulatoryChunk",
    "extract_cross_references",
]
