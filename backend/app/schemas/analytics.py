"""Pydantic schemas for analytics and benchmark responses."""
from typing import Optional
from datetime import datetime
from pydantic import BaseModel


class OverviewMetrics(BaseModel):
    total_requests: int
    successful_requests: int
    average_latency_ms: Optional[float]
    average_cost: Optional[float]
    average_confidence: Optional[float]
    escalation_rate: Optional[float]
    complexity_distribution: dict[str, int]
    strategy_distribution: dict[str, int]
    provider_distribution: dict[str, int]


class TimeSeriesPoint(BaseModel):
    timestamp: str
    value: float


class BenchmarkRunRequest(BaseModel):
    dataset_name: str = "default"
    execution_mode: str  # fixed / adaptive
    fixed_model: Optional[str] = None  # for fixed mode
    max_requests: Optional[int] = 20


class BenchmarkRunResponse(BaseModel):
    id: str
    benchmark_name: str
    execution_mode: str
    dataset_name: str
    total_requests: int
    successful_requests: int
    average_latency_ms: Optional[float]
    p95_latency_ms: Optional[float]
    average_cost: Optional[float]
    total_tokens: Optional[int]
    average_confidence: Optional[float]
    quality_score: Optional[float]
    escalation_rate: Optional[float]
    failure_rate: Optional[float]
    status: str
    created_at: datetime

    class Config:
        from_attributes = True


class BenchmarkComparisonResponse(BaseModel):
    fixed: Optional[BenchmarkRunResponse]
    adaptive: Optional[BenchmarkRunResponse]
    cost_savings_pct: Optional[float]
    latency_diff_pct: Optional[float]
    quality_diff: Optional[float]
