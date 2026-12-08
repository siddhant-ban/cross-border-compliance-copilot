"""LLM structured generation port contract."""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


class LlmUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class LlmResult[T: BaseModel](BaseModel):
    parsed: T
    raw_text: str
    model_id: str
    usage: LlmUsage = Field(default_factory=LlmUsage)
    latency_ms: float = 0.0


@runtime_checkable
class LlmPort(Protocol):
    @property
    def model_id(self) -> str: ...

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.0,
    ) -> LlmResult[T]: ...

    async def healthcheck(self) -> bool: ...
