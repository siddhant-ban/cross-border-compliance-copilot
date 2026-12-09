"""Sovereign-gated Cohere SDK v2 adapters for dev_hybrid mode only."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from typing import Any, TypeVar

import cohere
from cohere.types import (
    JsonObjectResponseFormatV2,
    SystemChatMessageV2,
    UserChatMessageV2,
)
from pydantic import BaseModel

from compliance_copilot.adapters.local_bm25 import MurmurSparseEncoder
from compliance_copilot.config import Settings
from compliance_copilot.domain.models import RetrievalProfile
from compliance_copilot.ports.llm import LlmResult, LlmUsage
from compliance_copilot.ports.retrieval_models import HybridVector, RankedCandidate

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_text(raw: str) -> str:
    stripped = raw.strip()
    match = _CODE_FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


class CohereRetrievalAdapter:
    """Cohere Embed v3 + Rerank v3.5 adapter; fails closed in SOVEREIGN_MODE=enclave."""

    def __init__(
        self,
        settings: Settings,
        client: cohere.AsyncClientV2 | None = None,
        sparse_encoder: MurmurSparseEncoder | None = None,
    ) -> None:
        settings.assert_external_saas_allowed("cohere_api")
        self._settings = settings
        self._client = client
        self._sparse = sparse_encoder or MurmurSparseEncoder()

    @property
    def profile(self) -> RetrievalProfile:
        return RetrievalProfile.COHERE_V3

    @property
    def collection_name(self) -> str:
        return RetrievalProfile.COHERE_V3.collection_name

    def _get_client(self) -> cohere.AsyncClientV2:
        self._settings.assert_external_saas_allowed("cohere_api")
        if self._client is None:
            self._client = cohere.AsyncClientV2(api_key=self._settings.cohere_api_key)
        return self._client

    async def _embed_with_input_type(
        self, texts: Sequence[str], input_type: str
    ) -> list[HybridVector]:
        self._settings.assert_external_saas_allowed("cohere_api")
        if not texts:
            return []
        client = self._get_client()
        response = await client.embed(
            model=self._settings.cohere_embed_model,
            input_type=input_type,
            texts=list(texts),
            embedding_types=["float"],
        )
        float_vectors = response.embeddings.float_ or []
        if len(float_vectors) != len(texts):
            raise RuntimeError(
                f"Cohere embed returned {len(float_vectors)} vectors for {len(texts)} inputs"
            )
        results: list[HybridVector] = []
        for text, dense in zip(texts, float_vectors, strict=True):
            sparse_indices, sparse_values = self._sparse.encode(text)
            results.append(
                HybridVector(
                    dense=[float(x) for x in dense],
                    sparse_indices=sparse_indices,
                    sparse_values=sparse_values,
                )
            )
        return results

    async def embed_documents(self, texts: Sequence[str]) -> list[HybridVector]:
        self._settings.assert_external_saas_allowed("cohere_api")
        return await self._embed_with_input_type(texts, input_type="search_document")

    async def embed_query(self, text: str) -> HybridVector:
        self._settings.assert_external_saas_allowed("cohere_api")
        vectors = await self._embed_with_input_type([text], input_type="search_query")
        return vectors[0]

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RankedCandidate],
        top_n: int,
    ) -> list[RankedCandidate]:
        self._settings.assert_external_saas_allowed("cohere_api")
        if not candidates or top_n <= 0:
            return []
        client = self._get_client()
        response = await client.rerank(
            model=self._settings.cohere_rerank_model,
            query=query,
            documents=[c.text for c in candidates],
            top_n=top_n,
        )
        reranked: list[RankedCandidate] = []
        for item in response.results:
            if 0 <= item.index < len(candidates):
                cand = candidates[item.index]
                reranked.append(
                    cand.model_copy(update={"score": float(item.relevance_score)})
                )
        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked[:top_n]

    async def healthcheck(self) -> bool:
        self._settings.assert_external_saas_allowed("cohere_api")
        return bool((self._settings.cohere_api_key or "").strip())


class CohereChatAdapter:
    """Cohere Chat v2 structured generation adapter; fails closed in SOVEREIGN_MODE=enclave."""

    def __init__(
        self,
        settings: Settings,
        client: cohere.AsyncClientV2 | None = None,
    ) -> None:
        settings.assert_external_saas_allowed("cohere_api")
        self._settings = settings
        self._client = client

    @property
    def model_id(self) -> str:
        return self._settings.cohere_chat_model

    def _get_client(self) -> cohere.AsyncClientV2:
        self._settings.assert_external_saas_allowed("cohere_api")
        if self._client is None:
            self._client = cohere.AsyncClientV2(api_key=self._settings.cohere_api_key)
        return self._client

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.0,
    ) -> LlmResult[T]:
        self._settings.assert_external_saas_allowed("cohere_api")
        start = time.perf_counter()
        client = self._get_client()

        response = await client.chat(
            model=self._settings.cohere_chat_model,
            messages=[
                SystemChatMessageV2(content=system_prompt),
                UserChatMessageV2(content=user_prompt),
            ],
            response_format=JsonObjectResponseFormatV2(json_schema=schema.model_json_schema()),
            temperature=temperature,
        )

        text_parts: list[str] = []
        content_items: Sequence[Any] = response.message.content or []
        for item in content_items:
            text_val = getattr(item, "text", None)
            if isinstance(text_val, str):
                text_parts.append(text_val)
        raw_text = "".join(text_parts)
        json_text = _extract_json_text(raw_text)
        parsed = schema.model_validate(json.loads(json_text))

        prompt_tokens = 0
        completion_tokens = 0
        if response.usage and response.usage.tokens:
            prompt_tokens = int(response.usage.tokens.input_tokens or 0)
            completion_tokens = int(response.usage.tokens.output_tokens or 0)

        latency_ms = (time.perf_counter() - start) * 1000.0
        return LlmResult[T](
            parsed=parsed,
            raw_text=raw_text,
            model_id=self._settings.cohere_chat_model,
            usage=LlmUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                estimated_cost_usd=0.0,
            ),
            latency_ms=latency_ms,
        )

    async def healthcheck(self) -> bool:
        self._settings.assert_external_saas_allowed("cohere_api")
        return bool((self._settings.cohere_api_key or "").strip())
