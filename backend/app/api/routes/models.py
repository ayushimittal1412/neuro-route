"""Model provider management endpoints."""
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.database.base import get_db
from app.models.db_models import ModelProvider
from app.schemas.models import ModelProviderCreate, ModelProviderUpdate, ModelProviderResponse, ProviderHealthResponse
from app.ai.providers.registry import get_all_provider_health
from app.core.security import get_current_user
import uuid

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("", response_model=list[ModelProviderResponse])
async def list_models(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    result = await db.execute(select(ModelProvider))
    providers = result.scalars().all()

    # Get live health
    health_list = await get_all_provider_health()
    health_map = {h.provider_name: h.status for h in health_list}

    response = []
    for p in providers:
        resp = ModelProviderResponse.model_validate(p)
        resp.status = health_map.get(p.provider_name, "unknown")
        response.append(resp)
    return response


@router.post("", response_model=ModelProviderResponse)
async def add_model(
    data: ModelProviderCreate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    provider = ModelProvider(id=str(uuid.uuid4()), **data.model_dump())
    db.add(provider)
    await db.commit()
    await db.refresh(provider)
    return ModelProviderResponse.model_validate(provider)


@router.patch("/{model_id}", response_model=ModelProviderResponse)
async def update_model(
    model_id: str,
    data: ModelProviderUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    provider = await db.get(ModelProvider, model_id)
    if not provider:
        raise HTTPException(status_code=404, detail="Model not found")
    for key, val in data.model_dump(exclude_unset=True).items():
        setattr(provider, key, val)
    await db.commit()
    await db.refresh(provider)
    return ModelProviderResponse.model_validate(provider)


@router.get("/health", response_model=list[ProviderHealthResponse])
async def get_model_health(current_user: dict = Depends(get_current_user)):
    health_list = await get_all_provider_health()
    return [
        ProviderHealthResponse(
            provider_name=h.provider_name,
            model_name=h.model_name,
            status=h.status,
            latency_ms=h.latency_ms,
            error=h.error,
            checked_at=h.checked_at,
        )
        for h in health_list
    ]
