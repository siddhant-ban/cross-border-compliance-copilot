"""Infrastructure adapters."""

from compliance_copilot.adapters.s3_object_store import InMemoryObjectStore, S3ObjectStore

__all__ = ["InMemoryObjectStore", "S3ObjectStore"]
