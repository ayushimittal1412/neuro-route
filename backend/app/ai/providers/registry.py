"""
Provider registry — central place to look up available providers.
Providers are instantiated once and cached. Failed providers are recorded but
do NOT crash the application.
"""
from typing import Optional
from app.ai.providers.base import BaseProvider, ProviderHealth
from app.ai.providers.gemini_provider import GeminiProvider
from app.ai.providers.ollama_provider import OllamaProvider
from app.core.logging import get_logger

logger = get_logger(__name__)

# Singleton instances
_providers: dict[str, BaseProvider] = {}
_initialized = False


def _build_providers() -> dict[str, BaseProvider]:
    return {
        "gemini": GeminiProvider(),
        "ollama": OllamaProvider(),
    }


def get_provider_registry() -> dict[str, BaseProvider]:
    global _providers, _initialized
    if not _initialized:
        _providers = _build_providers()
        _initialized = True
    return _providers


def get_provider(name: str) -> Optional[BaseProvider]:
    registry = get_provider_registry()
    return registry.get(name)


async def get_all_provider_health() -> list[ProviderHealth]:
    """Check health of all registered providers. Never raises."""
    registry = get_provider_registry()
    results = []
    for name, provider in registry.items():
        try:
            health = await provider.health_check()
        except Exception as e:
            from datetime import datetime, timezone
            from app.ai.providers.base import ProviderHealth as PH
            health = PH(
                provider_name=name,
                model_name=provider.model_name,
                status="unavailable",
                latency_ms=None,
                error=str(e),
                checked_at=datetime.now(timezone.utc),
            )
        results.append(health)
    return results


def select_provider_with_fallback(preferred: str, fallback_order: list[str]) -> Optional[BaseProvider]:
    """
    Return the preferred provider if available.
    Falls back through fallback_order and logs the substitution.
    Returns None if all providers are unavailable.
    """
    registry = get_provider_registry()
    for name in [preferred] + fallback_order:
        provider = registry.get(name)
        if provider is not None:
            if getattr(provider, "_available", None) is not False:
                if name != preferred:
                    logger.warning(
                        "Provider substitution",
                        preferred=preferred,
                        actual=name,
                        reason="preferred provider unavailable",
                    )
                return provider
    logger.error("All providers unavailable", tried=[preferred] + fallback_order)
    return None
