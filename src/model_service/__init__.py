"""Out-of-process GPU model service for BGE-M3 embeddings and reranking."""

from __future__ import annotations

from model_service.app import BgeM3ModelEngine, ModelEngineProtocol, create_app

__all__ = ["BgeM3ModelEngine", "ModelEngineProtocol", "create_app"]
