"""Retrieval and reranking port contracts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

from compliance_copilot.domain.models import RetrievalProfile


class HybridVector(BaseModel):
    """Hybrid dense (1024-d) + sparse vector representation for Qdrant."""

    dense: list[float]
    sparse_indices: list[int] = Field(default_factory=list)
    sparse_values: list[float] = Field(default_factory=list)

    @field_validator("dense")
    @classmethod
    def _validate_dense_dim(cls, value: list[float]) -> list[float]:
        if len(value) != 1024:
            raise ValueError(f"Expected 1024-d dense vector, got {len(value)}")
        return value


class RankedCandidate(BaseModel):
    """Candidate chunk passed into or returned from reranking."""

    chunk_id: str
    score: float
    text: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class EmbeddingRerankPort(Protocol):
    @property
    def profile(self) -> RetrievalProfile: ...

    @property
    def collection_name(self) -> str: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[HybridVector]: ...

    async def embed_query(self, text: str) -> HybridVector: ...

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RankedCandidate],
        top_n: int,
    ) -> list[RankedCandidate]: ...

    async def healthcheck(self) -> bool: ...
