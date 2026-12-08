"""12-factor configuration and fail-closed sovereignty guards."""

from __future__ import annotations

import os
from urllib.parse import urlparse

from pydantic_settings import BaseSettings, SettingsConfigDict

from compliance_copilot.domain.models import RetrievalProfile, SovereignMode

UPL_DISCLAIMER_TEXT = (
    "Informational compliance screening only — not legal advice or licensed "
    "customs brokerage representation."
)


class SovereigntyViolationError(RuntimeError):
    """Raised when an external SaaS or cross-region endpoint violates enclave sovereignty."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    sovereign_mode: SovereignMode = SovereignMode.ENCLAVE
    database_url: str = "postgresql+asyncpg://compliance:compliance@localhost:5432/compliance"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket: str = "compliance-copilot"
    s3_region: str = "ca-central-1"
    model_service_url: str = "http://localhost:8081"
    vllm_base_url: str = "http://localhost:8082/v1"
    vllm_model_id: str = "c4ai-command-r-v01"
    vllm_api_key: str = "enclave-local"
    cohere_api_key: str | None = None
    cohere_embed_model: str = "embed-multilingual-v3.0"
    cohere_rerank_model: str = "rerank-v3.5"
    cohere_chat_model: str = "command-a-03-2025"
    default_retrieval_profile: RetrievalProfile = RetrievalProfile.BGE_M3
    playbook_version: str = "v1"
    worker_poll_interval_seconds: float = 1.0
    worker_lease_seconds: int = 120
    otlp_endpoint: str | None = None
    log_level: str = "INFO"

    def enforce_sovereign_env(self) -> None:
        """Set offline HuggingFace / telemetry flags when operating in enclave mode."""
        if self.sovereign_mode == SovereignMode.ENCLAVE:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"
            os.environ["DO_NOT_TRACK"] = "1"

    def assert_external_saas_allowed(
        self, provider_name: str, endpoint: str | None = None
    ) -> None:
        """Fail closed in enclave mode or when cross-region prefixes (us.*, global.*) are used."""
        if self.sovereign_mode == SovereignMode.ENCLAVE:
            raise SovereigntyViolationError(
                f"External provider {provider_name!r} is forbidden in SOVEREIGN_MODE=enclave."
            )
        if endpoint is not None:
            normalized = endpoint.strip().lower()
            parsed = urlparse(normalized)
            host = parsed.hostname or normalized
            if (
                host.startswith(("us.", "global."))
                or "://us." in normalized
                or "://global." in normalized
            ):
                raise SovereigntyViolationError(
                    f"Cross-region endpoint {endpoint!r} for provider {provider_name!r} "
                    "violates Canadian sovereignty constraints."
                )

    def collection_for_profile(self, profile: RetrievalProfile) -> str:
        return profile.collection_name
