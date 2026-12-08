"""
Abstract base class for all AI providers.
Every provider must implement this interface so the router can swap them without
changing orchestration logic.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, AsyncIterator
from datetime import datetime, timezone


@dataclass
class ModelResponse:
    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    cost_estimated: float = 0.0
    cost_is_estimate: bool = True  # Always flag when cost is not provider-reported
    metadata: dict = field(default_factory=dict)

    @property
    def total_cost(self) -> float:
        return self.cost_estimated


@dataclass
class ProviderHealth:
    provider_name: str
    model_name: str
    status: str  # "available" / "unavailable" / "unknown"
    latency_ms: Optional[int]
    error: Optional[str]
    checked_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class BaseProvider(ABC):
    """Every LLM provider must subclass this."""

    provider_name: str = "base"
    model_name: str = "unknown"

    # Cost per 1K tokens (illustrative defaults; override per model)
    input_cost_per_1k: float = 0.0
    output_cost_per_1k: float = 0.0

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> ModelResponse:
        """Generate a response for the given prompt."""
        ...

    @abstractmethod
    async def stream_generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> AsyncIterator[str]:
        """Stream response tokens."""
        ...

    @abstractmethod
    async def health_check(self) -> ProviderHealth:
        """Return current availability status."""
        ...

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost from token counts using class-level rates."""
        return (
            (input_tokens / 1000) * self.input_cost_per_1k
            + (output_tokens / 1000) * self.output_cost_per_1k
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(provider={self.provider_name}, model={self.model_name})"
