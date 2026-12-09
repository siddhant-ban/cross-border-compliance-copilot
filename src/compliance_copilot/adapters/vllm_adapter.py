"""vLLM OpenAI-compatible adapter, $0 test doubles, and runtime LlmPort resolver."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar, Union, get_args, get_origin
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from compliance_copilot.adapters.cohere_adapters import CohereChatAdapter
from compliance_copilot.config import Settings, SovereigntyViolationError
from compliance_copilot.domain.models import Authority, SovereignMode, VerdictStatus
from compliance_copilot.ports.llm import LlmPort, LlmResult, LlmUsage

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_CLAUSE_HEADER_RE = re.compile(
    r"\[(?P<authority>CBSA|CUSMA|GAC)\s*\|\s*(?P<doc_id>[^|\]]+?)\s*"
    r"\|\s*(?P<section_id>[^|\]]+?)(?:\s*\|[^\]]*)?\]"
)
_OBLIGATION_RE = re.compile(
    r"(?:obligation_id|obligation)\s*[:=]\s*([A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)


def _extract_json_text(raw: str) -> str:
    stripped = raw.strip()
    match = _CODE_FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _is_local_enclave_host(endpoint: str) -> bool:
    parsed = urlparse(endpoint.strip().lower())
    host = parsed.hostname or ""
    if host in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}:
        return True
    # Single-label internal Docker Compose service hostnames (e.g. "vllm", "model-service")
    return bool(host and "." not in host)


def _assert_vllm_endpoint_allowed(settings: Settings, endpoint: str) -> None:
    parsed = urlparse(endpoint.strip().lower())
    host = parsed.hostname or endpoint.strip().lower()
    if (
        host.startswith(("us.", "global."))
        or "://us." in endpoint.lower()
        or "://global." in endpoint.lower()
    ):
        raise SovereigntyViolationError(
            f"Cross-region endpoint {endpoint!r} for vLLM violates sovereignty constraints."
        )
    if settings.sovereign_mode == SovereignMode.ENCLAVE and not _is_local_enclave_host(endpoint):
        settings.assert_external_saas_allowed("vllm", endpoint=endpoint)


class OpenAiCompatibleVllmAdapter:
    """OpenAI-compatible vLLM chat completions client supporting JSON-schema structured output."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        _assert_vllm_endpoint_allowed(settings, settings.vllm_base_url)
        self._settings = settings
        self._base_url = settings.vllm_base_url.rstrip("/")
        self._client = client
        self._timeout = timeout_seconds

    @property
    def model_id(self) -> str:
        return self._settings.vllm_model_id

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.0,
    ) -> LlmResult[T]:
        _assert_vllm_endpoint_allowed(self._settings, self._base_url)
        start = time.perf_counter()
        url = f"{self._base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._settings.vllm_api_key}"}
        payload: dict[str, Any] = {
            "model": self._settings.vllm_model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                    "strict": True,
                },
            },
        }

        if self._client is not None:
            resp = await self._client.post(
                url, json=payload, headers=headers, timeout=self._timeout
            )
            resp.raise_for_status()
            body: dict[str, Any] = resp.json()
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                body = resp.json()

        choices = body.get("choices", [])
        if not choices:
            raise RuntimeError("vLLM returned empty choices list")
        raw_text = str(choices[0].get("message", {}).get("content", ""))
        parsed = schema.model_validate(json.loads(_extract_json_text(raw_text)))

        usage_raw = body.get("usage") or {}
        prompt_tokens = int(usage_raw.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage_raw.get("completion_tokens", 0) or 0)
        total_tokens = int(usage_raw.get("total_tokens", prompt_tokens + completion_tokens) or 0)
        latency_ms = (time.perf_counter() - start) * 1000.0

        return LlmResult[T](
            parsed=parsed,
            raw_text=raw_text,
            model_id=self._settings.vllm_model_id,
            usage=LlmUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=0.0,
            ),
            latency_ms=latency_ms,
        )

    async def healthcheck(self) -> bool:
        _assert_vllm_endpoint_allowed(self._settings, self._base_url)
        url = f"{self._base_url}/models"
        headers = {"Authorization": f"Bearer {self._settings.vllm_api_key}"}
        try:
            if self._client is not None:
                resp = await self._client.get(url, headers=headers, timeout=3.0)
            else:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(url, headers=headers)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False


class ScriptedLlmAdapter:
    """$0 deterministic test double returning scripted schemas or callable responses."""

    def __init__(
        self,
        responses: Sequence[BaseModel | Callable[[str, str, type[Any]], BaseModel]] | None = None,
        handlers: dict[type[BaseModel], BaseModel | Callable[[str, str, type[Any]], BaseModel]]
        | None = None,
        model_id: str = "scripted-test-llm",
        default_factory: Callable[[type[Any]], BaseModel] | None = None,
    ) -> None:
        self._queue: list[BaseModel | Callable[[str, str, type[Any]], BaseModel]] = list(
            responses or []
        )
        self._handlers = dict(handlers or {})
        self._model_id = model_id
        self._default_factory = default_factory
        self.calls: list[tuple[str, str, type[BaseModel]]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.0,
    ) -> LlmResult[T]:
        self.calls.append((system_prompt, user_prompt, schema))
        selected: BaseModel | Callable[[str, str, type[Any]], BaseModel] | None = None
        if self._queue:
            selected = self._queue.pop(0)
        elif schema in self._handlers:
            selected = self._handlers[schema]

        if callable(selected) and not isinstance(selected, BaseModel):
            produced = selected(system_prompt, user_prompt, schema)
        elif isinstance(selected, BaseModel):
            produced = selected
        elif self._default_factory is not None:
            produced = self._default_factory(schema)
        else:
            raise RuntimeError(f"ScriptedLlmAdapter has no scripted response for {schema.__name__}")

        parsed = (
            produced
            if isinstance(produced, schema)
            else schema.model_validate(produced.model_dump())
        )
        raw_text = parsed.model_dump_json()
        return LlmResult[T](
            parsed=parsed,
            raw_text=raw_text,
            model_id=self._model_id,
            usage=LlmUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            latency_ms=0.1,
        )

    async def healthcheck(self) -> bool:
        return True


def _extract_grounded_clauses(prompt: str) -> list[dict[str, str]]:
    """Extract grounded regulatory clause metadata and verbatim quotes (>=20 chars) from prompt."""
    lines = prompt.splitlines()
    clauses: list[dict[str, str]] = []

    for idx, line in enumerate(lines):
        header_match = _CLAUSE_HEADER_RE.search(line)
        if not header_match:
            continue
        doc_id = header_match.group("doc_id").strip()
        section_id = header_match.group("section_id").strip()
        authority = header_match.group("authority").strip()

        quote = ""
        for lookahead in range(idx + 1, min(len(lines), idx + 6)):
            candidate = lines[lookahead].strip()
            if not candidate or _CLAUSE_HEADER_RE.search(candidate):
                if candidate and _CLAUSE_HEADER_RE.search(candidate):
                    break
                continue
            if len(candidate) >= 20:
                quote = candidate
                break
        if quote:
            clauses.append(
                {
                    "authority": authority,
                    "doc_id": doc_id,
                    "section_id": section_id,
                    "verbatim_quote": quote,
                }
            )

    if not clauses:
        for line in lines:
            stripped = line.strip()
            if len(stripped) >= 24 and ":" not in stripped[:18]:
                clauses.append(
                    {
                        "authority": Authority.CBSA.value,
                        "doc_id": "CBSA-GENERAL",
                        "section_id": "GENERAL",
                        "verbatim_quote": stripped,
                    }
                )
                break
    return clauses


def _unwrap_optional(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin is Union or str(origin) == "types.UnionType":
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _build_default_value(
    field_name: str,
    annotation: Any,
    user_prompt: str,
    extracted_clauses: list[dict[str, str]],
    obligation_id: str,
) -> Any:
    ann = _unwrap_optional(annotation)
    origin = get_origin(ann)

    if field_name == "obligation_id":
        return obligation_id
    if field_name == "verdict":
        return VerdictStatus.INSUFFICIENT_EVIDENCE
    if field_name == "authority":
        if extracted_clauses:
            try:
                return Authority(extracted_clauses[0]["authority"])
            except ValueError:
                pass
        return Authority.CBSA
    if field_name in {"citations", "citation_claims"} and origin is list:
        item_args = get_args(ann)
        item_type = item_args[0] if item_args else dict[str, str]
        if isinstance(item_type, type) and issubclass(item_type, BaseModel):
            return [
                item_type.model_validate(
                    {
                        "doc_id": c["doc_id"],
                        "section_id": c["section_id"],
                        "verbatim_quote": c["verbatim_quote"],
                    }
                )
                for c in extracted_clauses[:3]
            ]
        return [
            {
                "doc_id": c["doc_id"],
                "section_id": c["section_id"],
                "verbatim_quote": c["verbatim_quote"],
            }
            for c in extracted_clauses[:3]
        ]
    if field_name in {"rationale", "answer", "summary", "reasoning", "explanation"}:
        if extracted_clauses:
            c = extracted_clauses[0]
            return (
                f"Grounded in {c['doc_id']} ({c['section_id']}): "
                f'"{c["verbatim_quote"]}". '
                "Insufficient evidence for deterministic clearance without full human verification."
            )
        snippet = user_prompt.strip().splitlines()[0] if user_prompt.strip() else "No clauses."
        return f"Offline deterministic fallback evaluation for: {snippet[:160]}"

    if ann is VerdictStatus:
        return VerdictStatus.INSUFFICIENT_EVIDENCE
    if ann is Authority:
        return Authority.CBSA
    if ann is bool:
        return bool(extracted_clauses)
    if ann is int:
        return 0
    if ann is float:
        return 0.0
    if ann is str:
        return obligation_id if "id" in field_name else "offline-fallback"
    if origin is Literal:
        literal_vals = get_args(ann)
        return literal_vals[0] if literal_vals else ""
    if origin is list:
        return []
    if origin is dict:
        return {}
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return _populate_model(ann, user_prompt, extracted_clauses, obligation_id)
    return None


def _populate_model[M: BaseModel](
    schema: type[M],
    user_prompt: str,
    extracted_clauses: list[dict[str, str]],
    obligation_id: str,
) -> M:
    data: dict[str, Any] = {}
    special_fields = {"obligation_id", "verdict", "citations", "rationale", "answer", "summary"}
    for name, field_info in schema.model_fields.items():
        if name in special_fields or field_info.is_required():
            data[name] = _build_default_value(
                name, field_info.annotation, user_prompt, extracted_clauses, obligation_id
            )
    return schema.model_validate(data)


class DeterministicFallbackLlmAdapter:
    """Zero-network offline LlmPort extracting grounded substrings from prompt clauses."""

    def __init__(self, model_id: str = "deterministic-fallback-v1") -> None:
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.0,
    ) -> LlmResult[T]:
        start = time.perf_counter()
        ob_match = _OBLIGATION_RE.search(user_prompt) or _OBLIGATION_RE.search(system_prompt)
        obligation_id = ob_match.group(1) if ob_match else "OFFLINE-CHECK"
        clauses = _extract_grounded_clauses(user_prompt)
        parsed = _populate_model(schema, user_prompt, clauses, obligation_id)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return LlmResult[T](
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            model_id=self._model_id,
            usage=LlmUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            latency_ms=latency_ms,
        )

    async def healthcheck(self) -> bool:
        return True


async def resolve_llm_port(
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> LlmPort:
    """Probe vLLM (/models); fallback to Cohere in dev_hybrid or DeterministicFallbackLlmAdapter."""
    try:
        _assert_vllm_endpoint_allowed(settings, settings.vllm_base_url)
        vllm = OpenAiCompatibleVllmAdapter(settings, client=client)
        if await vllm.healthcheck():
            return vllm
    except SovereigntyViolationError:
        raise
    except httpx.HTTPError:
        pass

    if settings.sovereign_mode == SovereignMode.DEV_HYBRID and (
        settings.cohere_api_key or ""
    ).strip():
        return CohereChatAdapter(settings)

    return DeterministicFallbackLlmAdapter()
