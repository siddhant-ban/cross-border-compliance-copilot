"""S3/MinIO and in-memory ObjectStore implementations."""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING, Any

import boto3
from botocore.exceptions import ClientError

from compliance_copilot.ports.object_store import ObjectNotFoundError

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


def _is_not_found_error(exc: ClientError) -> bool:
    code = str(exc.response.get("Error", {}).get("Code", ""))
    return code in {"404", "NoSuchKey", "NoSuchBucket", "NotFound"}


class S3ObjectStore:
    """S3-compatible (MinIO / AWS S3 ca-central-1) ObjectStore adapter."""

    def __init__(
        self,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        region: str = "ca-central-1",
        client: S3Client | None = None,
    ) -> None:
        self._bucket = bucket
        self._region = region
        self._bucket_checked = False
        self._bucket_lock = threading.Lock()
        if client is not None:
            self._client: S3Client = client
        else:
            self._client = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                region_name=region,
            )

    def _ensure_bucket_sync(self) -> None:
        if self._bucket_checked:
            return
        with self._bucket_lock:
            if self._bucket_checked:
                return
            try:
                self._client.head_bucket(Bucket=self._bucket)
            except ClientError as exc:
                if not _is_not_found_error(exc):
                    raise
                try:
                    if self._region == "us-east-1":
                        self._client.create_bucket(Bucket=self._bucket)
                    else:
                        self._client.create_bucket(
                            Bucket=self._bucket,
                            CreateBucketConfiguration={"LocationConstraint": self._region},  # type: ignore[typeddict-item]
                        )
                except ClientError as create_exc:
                    code = str(create_exc.response.get("Error", {}).get("Code", ""))
                    if code not in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
                        raise
            self._bucket_checked = True

    def _put_bytes_sync(self, key: str, data: bytes, content_type: str) -> str:
        self._ensure_bucket_sync()
        self._client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
        )
        return key

    def _get_bytes_sync(self, key: str) -> bytes:
        self._ensure_bucket_sync()
        try:
            resp = self._client.get_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            if _is_not_found_error(exc):
                raise ObjectNotFoundError(key) from exc
            raise
        body = resp["Body"]
        return bytes(body.read())

    def _exists_sync(self, key: str) -> bool:
        self._ensure_bucket_sync()
        try:
            self._client.head_object(Bucket=self._bucket, Key=key)
            return True
        except ClientError as exc:
            if _is_not_found_error(exc):
                return False
            raise

    def _list_prefix_sync(self, prefix: str) -> list[str]:
        self._ensure_bucket_sync()
        keys: list[str] = []
        continuation: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self._bucket, "Prefix": prefix}
            if continuation is not None:
                kwargs["ContinuationToken"] = continuation
            resp = self._client.list_objects_v2(**kwargs)
            for item in resp.get("Contents", []):
                key = item.get("Key")
                if key is not None:
                    keys.append(str(key))
            if not resp.get("IsTruncated"):
                break
            continuation = resp.get("NextContinuationToken")
        return keys

    def _delete_prefix_sync(self, prefix: str) -> int:
        keys = self._list_prefix_sync(prefix)
        if not keys:
            return 0
        deleted_count = 0
        for i in range(0, len(keys), 1000):
            batch = keys[i : i + 1000]
            resp = self._client.delete_objects(
                Bucket=self._bucket,
                Delete={"Objects": [{"Key": k} for k in batch]},
            )
            deleted_count += len(resp.get("Deleted", batch))
        return deleted_count

    def _healthcheck_sync(self) -> bool:
        try:
            self._ensure_bucket_sync()
            return True
        except Exception:
            return False

    async def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        return await asyncio.to_thread(self._put_bytes_sync, key, data, content_type)

    async def get_bytes(self, key: str) -> bytes:
        return await asyncio.to_thread(self._get_bytes_sync, key)

    async def exists(self, key: str) -> bool:
        return await asyncio.to_thread(self._exists_sync, key)

    async def list_prefix(self, prefix: str) -> list[str]:
        return await asyncio.to_thread(self._list_prefix_sync, prefix)

    async def delete_prefix(self, prefix: str) -> int:
        return await asyncio.to_thread(self._delete_prefix_sync, prefix)

    async def healthcheck(self) -> bool:
        return await asyncio.to_thread(self._healthcheck_sync)


class InMemoryObjectStore:
    """Zero-infrastructure in-memory ObjectStore implementation for unit tests."""

    def __init__(self) -> None:
        self._objects: dict[str, tuple[bytes, str]] = {}

    async def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        self._objects[key] = (bytes(data), content_type)
        return key

    async def get_bytes(self, key: str) -> bytes:
        item = self._objects.get(key)
        if item is None:
            raise ObjectNotFoundError(key)
        return item[0]

    async def exists(self, key: str) -> bool:
        return key in self._objects

    async def list_prefix(self, prefix: str) -> list[str]:
        return sorted(k for k in self._objects if k.startswith(prefix))

    async def delete_prefix(self, prefix: str) -> int:
        to_delete = [k for k in self._objects if k.startswith(prefix)]
        for k in to_delete:
            del self._objects[k]
        return len(to_delete)

    async def healthcheck(self) -> bool:
        return True
