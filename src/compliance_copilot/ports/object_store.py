"""Object storage port contract."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class ObjectNotFoundError(FileNotFoundError):
    """Raised when an object key does not exist in ObjectStore."""


@runtime_checkable
class ObjectStore(Protocol):
    async def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str: ...

    async def get_bytes(self, key: str) -> bytes: ...

    async def exists(self, key: str) -> bool: ...

    async def list_prefix(self, prefix: str) -> list[str]: ...

    async def delete_prefix(self, prefix: str) -> int: ...

    async def healthcheck(self) -> bool: ...
