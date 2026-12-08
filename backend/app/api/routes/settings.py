"""System settings endpoints."""
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.database.base import get_db
from app.models.db_models import SystemSetting
from app.schemas.settings import SystemSettingsResponse, SystemSettingsUpdate
from app.core.config import get_settings
from app.core.security import get_current_user

router = APIRouter(prefix="/api/settings", tags=["settings"])
app_settings = get_settings()

DEFAULT_SETTINGS = {
    "confidence_threshold": str(app_settings.default_confidence_threshold),
    "max_token_budget": str(app_settings.max_token_budget),
    "max_cost_per_request": str(app_settings.max_cost_per_request),
    "max_execution_time_seconds": str(app_settings.max_execution_time_seconds),
    "max_escalation_attempts": str(app_settings.max_escalation_attempts),
    "default_model": app_settings.gemini_model,
    "embedding_model": app_settings.embedding_model,
    "rag_enabled": "true",
    "rag_top_k": "5",
}


async def _get_setting(db: AsyncSession, key: str) -> str:
    result = await db.execute(select(SystemSetting).where(SystemSetting.setting_key == key))
    setting = result.scalar_one_or_none()
    return setting.setting_value if setting else DEFAULT_SETTINGS.get(key, "")


async def _set_setting(db: AsyncSession, key: str, value: str) -> None:
    result = await db.execute(select(SystemSetting).where(SystemSetting.setting_key == key))
    setting = result.scalar_one_or_none()
    if setting:
        setting.setting_value = value
    else:
        from datetime import datetime, timezone
        import uuid
        db.add(SystemSetting(id=str(uuid.uuid4()), setting_key=key, setting_value=value))
    await db.commit()


@router.get("", response_model=SystemSettingsResponse)
async def get_settings_endpoint(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    return SystemSettingsResponse(
        confidence_threshold=float(await _get_setting(db, "confidence_threshold")),
        max_token_budget=int(await _get_setting(db, "max_token_budget")),
        max_cost_per_request=float(await _get_setting(db, "max_cost_per_request")),
        max_execution_time_seconds=int(await _get_setting(db, "max_execution_time_seconds")),
        max_escalation_attempts=int(await _get_setting(db, "max_escalation_attempts")),
        default_model=await _get_setting(db, "default_model"),
        embedding_model=await _get_setting(db, "embedding_model"),
        rag_enabled=(await _get_setting(db, "rag_enabled")).lower() == "true",
        rag_top_k=int(await _get_setting(db, "rag_top_k")),
    )


@router.patch("", response_model=SystemSettingsResponse)
async def update_settings(
    data: SystemSettingsUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    updates = data.model_dump(exclude_unset=True)
    for key, value in updates.items():
        await _set_setting(db, key, str(value).lower() if isinstance(value, bool) else str(value))
    return await get_settings_endpoint(db=db, current_user=current_user)
