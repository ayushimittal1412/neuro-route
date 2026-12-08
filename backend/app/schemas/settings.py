"""Pydantic schemas for system settings."""
from typing import Optional
from pydantic import BaseModel, Field


class SystemSettingsResponse(BaseModel):
    confidence_threshold: float
    max_token_budget: int
    max_cost_per_request: float
    max_execution_time_seconds: int
    max_escalation_attempts: int
    default_model: Optional[str]
    embedding_model: str
    rag_enabled: bool
    rag_top_k: int


class SystemSettingsUpdate(BaseModel):
    confidence_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    max_token_budget: Optional[int] = Field(None, ge=100, le=100000)
    max_cost_per_request: Optional[float] = Field(None, ge=0.0)
    max_execution_time_seconds: Optional[int] = Field(None, ge=5, le=300)
    max_escalation_attempts: Optional[int] = Field(None, ge=0, le=5)
    default_model: Optional[str] = None
    rag_enabled: Optional[bool] = None
    rag_top_k: Optional[int] = Field(None, ge=1, le=20)
