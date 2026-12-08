"""Pydantic schemas for model provider management."""
from typing import Optional
from datetime import datetime
from pydantic import BaseModel


class ModelProviderCreate(BaseModel):
    provider_name: str
    model_name: str
    model_type: str = "llm"
    capabilities: Optional[dict] = None
    configuration: Optional[dict] = None
    enabled: bool = True


class ModelProviderUpdate(BaseModel):
    enabled: Optional[bool] = None
    capabilities: Optional[dict] = None
    configuration: Optional[dict] = None


class ModelProviderResponse(BaseModel):
    id: str
    provider_name: str
    model_name: str
    model_type: str
    capabilities: Optional[dict]
    enabled: bool
    avg_latency_ms: Optional[float]
    total_requests: int
    total_tokens: int
    total_cost: float
    status: Optional[str] = None  # available/unavailable (from health check)
    created_at: datetime

    class Config:
        from_attributes = True


class ProviderHealthResponse(BaseModel):
    provider_name: str
    model_name: str
    status: str  # available / unavailable / unknown
    latency_ms: Optional[int]
    error: Optional[str] = None
    checked_at: datetime
