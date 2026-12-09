"""HTTP BGE-M3 retrieval/rerank adapter and $0 deterministic fake retrieval adapter."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import httpx

from compliance_copilot.adapters.local_bm25 import (
    MurmurSparseEncoder,
    fold_and_tokenize,
    murmurhash3_x86_32,
)
from compliance_copilot.config import Settings, SovereigntyViolationError
from compliance_copilot.domain.models import RetrievalProfile, SovereignMode
from compliance_copilot.ports.retrieval_models import HybridVector, RankedCandidate

_LOCAL_BGE_HOSTS = frozenset(
    {"localhost", "127.0.0.1", "::1", "model-service", "test", "testserver"}
)


def _validate_bge_endpoint(base_url: str, settings: Settings | None) -> None:
    normalized = base_url.strip().lower()
    parsed = urlparse(normalized)
    host = parsed.hostname or (
        normalized.split("/")[0].split(":")[0] if "://" not in normalized else ""
    )
    if (
        host.startswith(("us.", "global."))
        or "://us." in normalized
        or "://global." in normalized
    ):
        raise SovereigntyViolationError(
            f"Cross-region endpoint {base_url!r} for model_service violates "
            "Canadian sovereignty constraints."
        )
    if (
        settings is not None
        and settings.sovereign_mode == SovereignMode.ENCLAVE
        and host not in _LOCAL_BGE_HOSTS
    ):
        raise SovereigntyViolationError(
            f"External model_service endpoint {base_url!r} is forbidden in SOVEREIGN_MODE=enclave."
        )


class HttpBgeM3Adapter:
    """Calls out-of-process GPU model_service over HTTP."""

    def __init__(
        self,
        base_url: str = "http://localhost:8081",
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 180.0,
        settings: Settings | None = None,
    ) -> None:
        _validate_bge_endpoint(base_url, settings)
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._timeout = timeout_seconds
        self._settings = settings

    @property
    def profile(self) -> RetrievalProfile:
        return RetrievalProfile.BGE_M3

    @property
    def collection_name(self) -> str:
        return RetrievalProfile.BGE_M3.collection_name

    async def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        _validate_bge_endpoint(self._base_url, self._settings)
        url = f"{self._base_url}{path}"
        if self._client is not None:
            response = await self._client.post(url, json=payload, timeout=self._timeout)
            response.raise_for_status()
            data: dict[str, Any] = response.json()
            return data

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data

    async def embed_documents(self, texts: Sequence[str]) -> list[HybridVector]:
        if not texts:
            return []
        data = await self._post_json("/v1/embed", {"texts": list(texts), "is_query": False})
        raw_vectors = data.get("vectors", [])
        return [HybridVector.model_validate(item) for item in raw_vectors]

    async def embed_query(self, text: str) -> HybridVector:
        data = await self._post_json("/v1/embed", {"texts": [text], "is_query": True})
        raw_vectors = data.get("vectors", [])
        if not raw_vectors:
            raise RuntimeError("model_service /v1/embed returned empty vectors list")
        return HybridVector.model_validate(raw_vectors[0])

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RankedCandidate],
        top_n: int,
    ) -> list[RankedCandidate]:
        if not candidates or top_n <= 0:
            return []
        data = await self._post_json(
            "/v1/rerank",
            {
                "query": query,
                "documents": [candidate.text for candidate in candidates],
                "top_n": top_n,
            },
        )
        results = data.get("results", [])
        reranked: list[RankedCandidate] = []
        for item in results:
            idx = int(item["index"])
            if 0 <= idx < len(candidates):
                cand = candidates[idx]
                reranked.append(
                    cand.model_copy(update={"score": float(item["score"])})
                )
        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked[:top_n]

    async def healthcheck(self) -> bool:
        _validate_bge_endpoint(self._base_url, self._settings)
        url = f"{self._base_url}/healthz"
        try:
            if self._client is not None:
                resp = await self._client.get(url, timeout=5.0)
            else:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(url)
            if resp.status_code != 200:
                return False
            body: dict[str, Any] = resp.json()
            return body.get("status") == "ok"
        except httpx.HTTPError:
            return False


class DeterministicFakeRetrievalAdapter:
    """$0 zero-network deterministic hybrid embedding + reranking adapter for unit/eval tests."""

    def __init__(
        self,
        profile: RetrievalProfile = RetrievalProfile.BGE_M3,
        sparse_encoder: MurmurSparseEncoder | None = None,
    ) -> None:
        self._profile = profile
        self._sparse = sparse_encoder or MurmurSparseEncoder()

    @property
    def profile(self) -> RetrievalProfile:
        return self._profile

    @property
    def collection_name(self) -> str:
        return self._profile.collection_name

    def _dense_vector(self, text: str) -> list[float]:
        dims = [0.0] * 1024
        tokens = fold_and_tokenize(text)
        if not tokens:
            dims[0] = 1.0
            return dims

        for tok in tokens:
            h1 = murmurhash3_x86_32(tok.encode("utf-8"), seed=17)
            h2 = murmurhash3_x86_32(tok.encode("utf-8"), seed=53)
            idx1 = h1 % 1024
            idx2 = h2 % 1024
            sign1 = 1.0 if ((h1 >> 31) & 1) == 0 else -1.0
            sign2 = 1.0 if ((h2 >> 31) & 1) == 0 else -1.0
            dims[idx1] += sign1
            dims[idx2] += 0.5 * sign2

        norm = math.sqrt(sum(v * v for v in dims))
        if norm == 0.0:
            dims[0] = 1.0
            return dims
        return [v / norm for v in dims]

    def _encode_one(self, text: str) -> HybridVector:
        dense = self._dense_vector(text)
        sparse_indices, sparse_values = self._sparse.encode(text)
        return HybridVector(
            dense=dense,
            sparse_indices=sparse_indices,
            sparse_values=sparse_values,
        )

    async def embed_documents(self, texts: Sequence[str]) -> list[HybridVector]:
        return [self._encode_one(t) for t in texts]

    async def embed_query(self, text: str) -> HybridVector:
        return self._encode_one(text)

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RankedCandidate],
        top_n: int,
    ) -> list[RankedCandidate]:
        if not candidates or top_n <= 0:
            return []

        query_tokens = set(fold_and_tokenize(query))
        query_dense = self._dense_vector(query)

        scored: list[RankedCandidate] = []
        for cand in candidates:
            cand_tokens = set(fold_and_tokenize(cand.text))
            overlap = (
                len(query_tokens & cand_tokens) / max(1, len(query_tokens))
                if query_tokens
                else 0.0
            )
            cand_dense = self._dense_vector(cand.text)
            cosine = sum(a * b for a, b in zip(query_dense, cand_dense, strict=True))
            combined_score = (0.7 * overlap) + (0.3 * max(0.0, cosine))
            scored.append(cand.model_copy(update={"score": float(combined_score)}))

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_n]

    async def healthcheck(self) -> bool:
        return True
