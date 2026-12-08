"""Infrastructure adapters (lazy-loaded so lightweight submodules avoid heavy deps)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from compliance_copilot.adapters.s3_object_store import InMemoryObjectStore, S3ObjectStore

__all__ = ["InMemoryObjectStore", "S3ObjectStore"]


def __getattr__(name: str) -> Any:
    if name in {"InMemoryObjectStore", "S3ObjectStore"}:
        from compliance_copilot.adapters.s3_object_store import (
            InMemoryObjectStore,
            S3ObjectStore,
        )

        return InMemoryObjectStore if name == "InMemoryObjectStore" else S3ObjectStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
