"""
Dynamic model router.
Selects the optimal execution strategy for each request based on:
  - Complexity estimate
  - Provider availability
  - Budget constraints
  - Capability requirements

Every routing decision is recorded with its rationale.
"""
from dataclasses import dataclass, field
from typing import Optional
from app.ai.complexity.estimator import ComplexityEstimate
from app.ai.providers.base import BaseProvider
from app.ai.providers.registry import get_provider_registry, select_provider_with_fallback
from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


STRATEGIES = {
    "DIRECT_LOCAL":    "Low complexity → local LLM, no retrieval",
    "RAG_LOCAL":       "Low complexity + retrieval → local LLM with RAG",
    "LOW_REMOTE_FALLBACK": "Low complexity → Gemini fallback when local is unavailable",
    "RAG_LOW_REMOTE_FALLBACK": "Low complexity + retrieval → Gemini fallback with RAG",
    "MEDIUM_LOCAL_FALLBACK": "Medium complexity → local LLM fallback (degraded)",
    "RAG_MEDIUM_LOCAL_FALLBACK": "Medium complexity + retrieval → local LLM fallback with RAG",
    "MEDIUM_DIRECT":   "Medium complexity → Gemini Flash, no retrieval",
    "RAG_MEDIUM":      "Medium complexity + retrieval → Gemini Flash with RAG",
    "TOOL_MEDIUM":     "Medium complexity + tools → tools + Gemini Flash",
    "TOOL_MEDIUM_RAG": "Medium complexity + tools and retrieval → tools + Gemini Flash with RAG",
    "ADVANCED_DIRECT": "High complexity → Gemini Pro/Flash, no tools",
    "RAG_ADVANCED":    "High complexity + retrieval → Gemini with RAG",
    "ADVANCED_TOOL":   "High complexity + tools → tools + Gemini Flash",
    "ADVANCED_TOOL_RAG": "High complexity + tools and retrieval → tools + Gemini Flash with RAG",
    "ADVANCED_VERIFIED": "High complexity → Gemini Flash + verification",
    "ADVANCED_VERIFIED_RAG": "High complexity + retrieval → Gemini with RAG and verification",
    "ADVANCED_LOCAL_FALLBACK": "High complexity → local LLM fallback (degraded)",
    "RAG_ADVANCED_LOCAL_FALLBACK": "High complexity + retrieval → local LLM fallback with RAG",
    "BUDGET_CONSTRAINED": "Budget tight → cheapest available path",
    "FALLBACK_ONLY":   "All preferred providers unavailable → fallback",
}


@dataclass
class RoutingDecision:
    strategy: str
    primary_provider: str       # provider name ("gemini" / "ollama")
    primary_model: str          # model name
    fallback_provider: Optional[str]
    use_retrieval: bool
    use_tools: bool
    use_verification: bool
    budget_limited: bool
    rationale: list[str]
    estimated_cost: float = 0.0


class ModelRouter:
    """
    Pure routing logic — does not execute inference.
    Takes a ComplexityEstimate and returns a RoutingDecision.
    """

    def route(
        self,
        estimate: ComplexityEstimate,
        max_cost: Optional[float] = None,
        available_providers: Optional[list[str]] = None,
    ) -> RoutingDecision:
        """
        Decide the execution strategy.
        available_providers: list of provider names currently healthy.
                             If None, queries registry.
        """
        if available_providers is None:
            available_providers = self._get_available_providers()

        effective_max_cost = max_cost or settings.max_cost_per_request
        complexity = estimate.complexity
        budget_tight = effective_max_cost < 0.01
        rationale: list[str] = []

        rationale.append(f"Complexity: {complexity} (probs={estimate.probabilities})")
        rationale.append(f"Budget ceiling: ${effective_max_cost:.4f}")

        # Provider availability
        gemini_up = "gemini" in available_providers
        ollama_up = "ollama" in available_providers

        if not gemini_up:
            rationale.append("Gemini unavailable — will use Ollama or fallback")
        if not ollama_up:
            rationale.append("Ollama unavailable")

        # Determine tool/retrieval needs
        use_retrieval = estimate.requires_retrieval
        use_tools = estimate.requires_tools
        use_verification = estimate.requires_verification

        if budget_tight:
            rationale.append("Budget is tight — routing to local or cheapest path")
            primary_provider = "ollama" if ollama_up else ("gemini" if gemini_up else "none")
            return RoutingDecision(
                strategy="BUDGET_CONSTRAINED",
                primary_provider=primary_provider,
                primary_model=settings.ollama_model if primary_provider == "ollama" else settings.gemini_model,
                fallback_provider=None,
                use_retrieval=use_retrieval,
                use_tools=False,  # tools add latency/cost
                use_verification=False,
                budget_limited=True,
                rationale=rationale,
                estimated_cost=0.0,
            )

        if complexity == "LOW":
            if ollama_up:
                strategy = "RAG_LOCAL" if use_retrieval else "DIRECT_LOCAL"
                rationale.append("Low complexity → local LLM")
                provider = "ollama"
                model = settings.ollama_model
                fallback = "gemini" if gemini_up else None
            elif gemini_up:
                strategy = (
                    "RAG_LOW_REMOTE_FALLBACK"
                    if use_retrieval
                    else "LOW_REMOTE_FALLBACK"
                )
                rationale.append("Low complexity but Ollama unavailable → Gemini Flash")
                provider = "gemini"
                model = settings.gemini_model
                fallback = None
            else:
                strategy = "FALLBACK_ONLY"
                rationale.append("No providers available")
                provider = "none"
                model = "none"
                fallback = None

            return RoutingDecision(
                strategy=strategy,
                primary_provider=provider,
                primary_model=model,
                fallback_provider=fallback,
                use_retrieval=use_retrieval,
                use_tools=use_tools,
                use_verification=False,
                budget_limited=False,
                rationale=rationale,
                estimated_cost=0.0,
            )

        elif complexity == "MEDIUM":
            if gemini_up:
                if use_tools:
                    strategy = "TOOL_MEDIUM_RAG" if use_retrieval else "TOOL_MEDIUM"
                elif use_retrieval:
                    strategy = "RAG_MEDIUM"
                else:
                    strategy = "MEDIUM_DIRECT"
                provider = "gemini"
                model = settings.gemini_model
                fallback = "ollama" if ollama_up else None
                rationale.append(f"Medium complexity → Gemini ({strategy})")
            elif ollama_up:
                strategy = (
                    "RAG_MEDIUM_LOCAL_FALLBACK"
                    if use_retrieval
                    else "MEDIUM_LOCAL_FALLBACK"
                )
                provider = "ollama"
                model = settings.ollama_model
                fallback = None
                rationale.append("Medium complexity but Gemini unavailable → Ollama fallback")
            else:
                strategy = "FALLBACK_ONLY"
                provider = "none"
                model = "none"
                fallback = None
                rationale.append("No providers available")

            return RoutingDecision(
                strategy=strategy,
                primary_provider=provider,
                primary_model=model,
                fallback_provider=fallback,
                use_retrieval=use_retrieval,
                use_tools=use_tools,
                use_verification=False,
                budget_limited=False,
                rationale=rationale,
            )

        else:  # HIGH
            if gemini_up:
                if use_tools:
                    strategy = "ADVANCED_TOOL_RAG" if use_retrieval else "ADVANCED_TOOL"
                elif use_verification and use_retrieval:
                    strategy = "ADVANCED_VERIFIED_RAG"
                elif use_verification:
                    strategy = "ADVANCED_VERIFIED"
                elif use_retrieval:
                    strategy = "RAG_ADVANCED"
                else:
                    strategy = "ADVANCED_DIRECT"
                provider = "gemini"
                model = settings.gemini_model
                fallback = "ollama" if ollama_up else None
                rationale.append(f"High complexity → Gemini ({strategy})")
            elif ollama_up:
                strategy = (
                    "RAG_ADVANCED_LOCAL_FALLBACK"
                    if use_retrieval
                    else "ADVANCED_LOCAL_FALLBACK"
                )
                provider = "ollama"
                model = settings.ollama_model
                fallback = None
                rationale.append("High complexity but Gemini unavailable → Ollama (degraded)")
            else:
                strategy = "FALLBACK_ONLY"
                provider = "none"
                model = "none"
                fallback = None
                rationale.append("No providers available for high-complexity request")

            return RoutingDecision(
                strategy=strategy,
                primary_provider=provider,
                primary_model=model,
                fallback_provider=fallback,
                use_retrieval=use_retrieval,
                use_tools=use_tools,
                use_verification=use_verification,
                budget_limited=False,
                rationale=rationale,
            )

    def _get_available_providers(self) -> list[str]:
        """Check registry for providers that are not marked as down."""
        registry = get_provider_registry()
        available = []
        for name, provider in registry.items():
            if getattr(provider, "_available", None) is not False:
                available.append(name)
        return available


# Module-level singleton
_router: Optional[ModelRouter] = None


def get_router() -> ModelRouter:
    global _router
    if _router is None:
        _router = ModelRouter()
    return _router
