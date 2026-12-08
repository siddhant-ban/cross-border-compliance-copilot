"""Hybrid Qdrant Dense+Sparse RRF retrieval with 1-hop regulatory cross-reference expansion."""

from compliance_copilot.retrieval.retriever import (
    HybridRetriever,
    RetrievalBundle,
    RetrievedClause,
)

__all__ = [
    "HybridRetriever",
    "RetrievalBundle",
    "RetrievedClause",
]
