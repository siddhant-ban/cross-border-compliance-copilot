"""Corpus acquisition from local enclave seed or dev_hybrid HTTP + ObjectStore cache."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel

from compliance_copilot.config import Settings
from compliance_copilot.domain.models import Authority, SovereignMode
from compliance_copilot.ports.object_store import ObjectStore


class FetchedCorpusDoc(BaseModel):
    doc_id: str
    authority: Authority
    title: str
    source_url: str
    filename: str
    raw_bytes: bytes
    sha256: str
    object_key: str
    version_tag: str = "v1"


class CorpusFetcher:
    """Fetches authoritative regulatory documents with 0 HTTP calls in enclave mode."""

    def __init__(
        self,
        settings: Settings,
        object_store: ObjectStore,
        seed_root: Path | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._object_store = object_store
        self._seed_root = seed_root
        self._http_client = http_client

    def _resolve_seed_path(self, manifest_path: Path, raw_seed: str) -> Path:
        candidate = Path(raw_seed)
        if candidate.is_absolute() and candidate.is_file():
            return candidate
        search_bases: list[Path] = []
        if self._seed_root is not None:
            search_bases.append(self._seed_root)
        search_bases.extend([manifest_path.parent.parent, manifest_path.parent, Path.cwd()])
        for base in search_bases:
            resolved = base / candidate
            if resolved.is_file():
                return resolved
        raise FileNotFoundError(
            f"Seed corpus file {raw_seed!r} could not be resolved relative to {manifest_path}"
        )

    async def _download_http(self, source_url: str) -> bytes | None:
        if not source_url:
            return None
        try:
            if self._http_client is not None:
                resp = await self._http_client.get(source_url, timeout=15.0)
            else:
                async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                    resp = await client.get(source_url)
            if resp.status_code == 200 and resp.content:
                return bytes(resp.content)
        except httpx.HTTPError:
            return None
        return None

    async def fetch_all(
        self,
        manifest_path: Path,
        snapshot_id: str = "snap-v1",
    ) -> list[FetchedCorpusDoc]:
        """Fetch all documents listed in manifest_path and cache raw bytes in ObjectStore."""
        loaded: Any = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            entries = loaded.get("documents", [])
        elif isinstance(loaded, list):
            entries = loaded
        else:
            raise ValueError(f"Invalid corpus manifest format in {manifest_path}")

        docs: list[FetchedCorpusDoc] = []
        for raw_entry in entries:
            entry: dict[str, Any] = dict(raw_entry)
            doc_id = str(entry["doc_id"])
            authority = Authority(str(entry["authority"]))
            title = str(entry.get("title", doc_id))
            source_url = str(entry.get("source_url", ""))
            version_tag = str(entry.get("version_tag", "v1"))
            seed_rel = entry.get("seed_path") or entry.get("seed_file")
            filename = (
                Path(str(seed_rel)).name if seed_rel is not None else f"{doc_id.lower()}.md"
            )
            object_key = f"corpus/{snapshot_id}/{doc_id}/{filename}"

            if await self._object_store.exists(object_key):
                raw_bytes = await self._object_store.get_bytes(object_key)
            else:
                raw_bytes_opt: bytes | None = None
                if self._settings.sovereign_mode == SovereignMode.DEV_HYBRID:
                    raw_bytes_opt = await self._download_http(source_url)
                if raw_bytes_opt is None:
                    if seed_rel is None:
                        raise FileNotFoundError(
                            f"No seed_path configured for {doc_id!r} and no HTTP content available"
                        )
                    seed_file = self._resolve_seed_path(manifest_path, str(seed_rel))
                    raw_bytes = seed_file.read_bytes()
                else:
                    raw_bytes = raw_bytes_opt
                await self._object_store.put_bytes(
                    object_key,
                    raw_bytes,
                    content_type="text/markdown; charset=utf-8",
                )

            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            docs.append(
                FetchedCorpusDoc(
                    doc_id=doc_id,
                    authority=authority,
                    title=title,
                    source_url=source_url,
                    filename=filename,
                    raw_bytes=raw_bytes,
                    sha256=sha256,
                    object_key=object_key,
                    version_tag=version_tag,
                )
            )

        return docs
