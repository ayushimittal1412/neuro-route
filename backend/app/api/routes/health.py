"""Health check endpoints."""
from datetime import datetime, timezone
from fastapi import APIRouter
from app.ai.providers.registry import get_all_provider_health
from app.core.config import get_settings

router = APIRouter(prefix="/api/health", tags=["health"])
settings = get_settings()


@router.get("")
async def health():
    return {
        "status": "success",
        "data": {
            "service": settings.app_name,
            "version": settings.version,
            "environment": settings.app_env,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    }


@router.get("/providers")
async def provider_health():
    health_results = await get_all_provider_health()
    return {
        "status": "success",
        "data": [
            {
                "provider_name": h.provider_name,
                "model_name": h.model_name,
                "status": h.status,
                "latency_ms": h.latency_ms,
                "error": h.error,
                "checked_at": h.checked_at.isoformat(),
            }
            for h in health_results
        ],
    }
