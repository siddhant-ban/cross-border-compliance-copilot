"""FastAPI microservice hosting BGE-M3 dense+sparse embedding and BGE reranker on RTX 3060."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from fastapi import FastAPI
from pydantic import BaseModel, Field

from compliance_copilot.adapters.local_bm25 import MurmurSparseEncoder


class EmbedRequest(BaseModel):
    texts: list[str]
    is_query: bool = False


class EmbedVectorItem(BaseModel):
    dense: list[float]
    sparse_indices: list[int] = Field(default_factory=list)
    sparse_values: list[float] = Field(default_factory=list)


class EmbedResponse(BaseModel):
    vectors: list[EmbedVectorItem]


class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    top_n: int = 6


class RerankResultItem(BaseModel):
    index: int
    score: float


class RerankResponse(BaseModel):
    results: list[RerankResultItem]


class HealthzResponse(BaseModel):
    status: str = "ok"
    models_loaded: bool
    device: str
    vram_allocated_mb: float


@runtime_checkable
class ModelEngineProtocol(Protocol):
    def embed(
        self, texts: Sequence[str], is_query: bool = False
    ) -> Sequence[EmbedVectorItem | dict[str, Any]]: ...

    def rerank(
        self, query: str, documents: Sequence[str], top_n: int
    ) -> Sequence[RerankResultItem | dict[str, Any]]: ...

    def device_info(self) -> dict[str, Any]: ...


class BgeM3ModelEngine:
    """Lazy-loading RTX 3060 (6 GB VRAM) engine for BAAI/bge-m3 and BAAI/bge-reranker-v2-m3."""

    def __init__(
        self,
        embed_model_name: str = "BAAI/bge-m3",
        rerank_model_name: str = "BAAI/bge-reranker-v2-m3",
        batch_size: int = 16,
        max_length: int = 512,
        use_fp16: bool = True,
    ) -> None:
        if not 1 <= batch_size <= 16:
            raise ValueError(f"batch_size must be in [1, 16] for 6GB VRAM budget, got {batch_size}")
        if not 1 <= max_length <= 1024:
            raise ValueError(f"max_length must be in [1, 1024], got {max_length}")
        self.embed_model_name = embed_model_name
        self.rerank_model_name = rerank_model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_fp16 = use_fp16

        self._models_loaded = False
        self._load_lock = threading.Lock()
        self._device = "cpu"
        self._embed_tokenizer: Any = None
        self._embed_model: Any = None
        self._rerank_tokenizer: Any = None
        self._rerank_model: Any = None
        self._sparse_encoder = MurmurSparseEncoder()

    def load(self) -> None:
        if self._models_loaded:
            return
        with self._load_lock:
            if self._models_loaded:
                return
            import torch
            from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

            local_only = (
                os.getenv("HF_HUB_OFFLINE") == "1" or os.getenv("TRANSFORMERS_OFFLINE") == "1"
            )
            has_cuda = torch.cuda.is_available()
            self._device = "cuda:0" if has_cuda else "cpu"
            dtype = torch.float16 if (has_cuda and self.use_fp16) else torch.float32

            tokenizer_cls: Any = AutoTokenizer
            self._embed_tokenizer = tokenizer_cls.from_pretrained(
                self.embed_model_name, local_files_only=local_only
            )
            self._embed_model = (
                AutoModel.from_pretrained(
                    self.embed_model_name, torch_dtype=dtype, local_files_only=local_only
                )
                .to(self._device)
                .eval()
            )

            self._rerank_tokenizer = tokenizer_cls.from_pretrained(
                self.rerank_model_name, local_files_only=local_only
            )
            self._rerank_model = (
                AutoModelForSequenceClassification.from_pretrained(
                    self.rerank_model_name, torch_dtype=dtype, local_files_only=local_only
                )
                .to(self._device)
                .eval()
            )
            self._models_loaded = True

    def embed(
        self, texts: Sequence[str], is_query: bool = False
    ) -> list[dict[str, Any]]:
        if not texts:
            return []
        self.load()
        import torch
        import torch.nn.functional as functional

        _ = is_query
        vectors: list[dict[str, Any]] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = list(texts[start : start + self.batch_size])
                encoded = self._embed_tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
                outputs = self._embed_model(**encoded)
                cls_embeddings = outputs.last_hidden_state[:, 0]
                normalized = functional.normalize(cls_embeddings.float(), p=2, dim=1)
                dense_rows: list[list[float]] = normalized.cpu().tolist()

                for text, dense in zip(batch_texts, dense_rows, strict=True):
                    sparse_indices, sparse_values = self._sparse_encoder.encode(text)
                    vectors.append(
                        {
                            "dense": dense,
                            "sparse_indices": sparse_indices,
                            "sparse_values": sparse_values,
                        }
                    )
        return vectors

    def rerank(
        self, query: str, documents: Sequence[str], top_n: int
    ) -> list[dict[str, Any]]:
        if not documents or top_n <= 0:
            return []
        self.load()
        import torch

        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(documents), self.batch_size):
                batch_docs = list(documents[start : start + self.batch_size])
                pairs = [[query, doc] for doc in batch_docs]
                encoded = self._rerank_tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
                logits = self._rerank_model(**encoded).logits.view(-1).float()
                batch_scores: list[float] = torch.sigmoid(logits).cpu().tolist()
                scores.extend(batch_scores)

        ranked = [
            {"index": idx, "score": float(score)} for idx, score in enumerate(scores)
        ]
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[:top_n]

    def device_info(self) -> dict[str, Any]:
        vram_mb = 0.0
        if self._models_loaded and self._device.startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                vram_mb = float(torch.cuda.memory_allocated() / (1024 * 1024))
        return {
            "models_loaded": self._models_loaded,
            "device": self._device,
            "vram_allocated_mb": vram_mb,
        }


def create_app(engine: ModelEngineProtocol | None = None) -> FastAPI:
    """Create the model_service FastAPI application with an optional injectable engine."""
    application = FastAPI(title="Compliance Copilot GPU Model Service", version="0.1.0")
    active_engine: ModelEngineProtocol = engine if engine is not None else BgeM3ModelEngine()
    application.state.engine = active_engine

    @application.get("/healthz", response_model=HealthzResponse)
    async def healthz() -> HealthzResponse:
        info = application.state.engine.device_info()
        return HealthzResponse(
            status="ok",
            models_loaded=bool(info.get("models_loaded", False)),
            device=str(info.get("device", "cpu")),
            vram_allocated_mb=float(info.get("vram_allocated_mb", 0.0)),
        )

    @application.post("/v1/embed", response_model=EmbedResponse)
    async def embed(request: EmbedRequest) -> EmbedResponse:
        if not request.texts:
            return EmbedResponse(vectors=[])
        raw_vectors = await asyncio.to_thread(
            application.state.engine.embed, request.texts, request.is_query
        )
        items = [
            item
            if isinstance(item, EmbedVectorItem)
            else EmbedVectorItem.model_validate(item)
            for item in raw_vectors
        ]
        return EmbedResponse(vectors=items)

    @application.post("/v1/rerank", response_model=RerankResponse)
    async def rerank(request: RerankRequest) -> RerankResponse:
        if not request.documents or request.top_n <= 0:
            return RerankResponse(results=[])
        raw_results = await asyncio.to_thread(
            application.state.engine.rerank,
            request.query,
            request.documents,
            request.top_n,
        )
        items = [
            item
            if isinstance(item, RerankResultItem)
            else RerankResultItem.model_validate(item)
            for item in raw_results
        ]
        items.sort(key=lambda r: r.score, reverse=True)
        return RerankResponse(results=items[: request.top_n])

    return application


app = create_app()
