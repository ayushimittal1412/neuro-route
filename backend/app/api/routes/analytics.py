"""Analytics and benchmark endpoints."""
import uuid
import asyncio
from datetime import datetime, timezone, timedelta
from typing import Optional
from fastapi import APIRouter, Depends, Query
from typing import Literal
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, desc

from app.database.base import get_db
from app.models.db_models import InferenceRequest, BenchmarkRun, BenchmarkResult
from app.schemas.analytics import (
    OverviewMetrics, BenchmarkRunRequest, BenchmarkRunResponse, BenchmarkComparisonResponse
)
from app.core.security import get_current_user
from app.core.logging import get_logger
from app.core.config import get_settings

router = APIRouter(prefix="/api/analytics", tags=["analytics"])
logger = get_logger(__name__)
settings = get_settings()


@router.get("/overview")
async def get_overview(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    result = await db.execute(select(InferenceRequest))
    requests = result.scalars().all()

    total = len(requests)
    successful = sum(1 for r in requests if r.status == "success")

    latencies = [r.total_latency_ms for r in requests if r.total_latency_ms is not None]
    costs = [r.estimated_cost for r in requests if r.estimated_cost is not None]
    confidences = [r.confidence_score for r in requests if r.confidence_score is not None]
    escalations = sum(1 for r in requests if (r.escalation_count or 0) > 0)

    complexity_dist: dict[str, int] = {}
    strategy_dist: dict[str, int] = {}
    provider_dist: dict[str, int] = {}

    for r in requests:
        if r.complexity:
            complexity_dist[r.complexity] = complexity_dist.get(r.complexity, 0) + 1
        if r.selected_strategy:
            strategy_dist[r.selected_strategy] = strategy_dist.get(r.selected_strategy, 0) + 1
        if r.selected_model:
            provider = "gemini" if "gemini" in (r.selected_model or "").lower() else "ollama"
            provider_dist[provider] = provider_dist.get(provider, 0) + 1

    return {
        "status": "success",
        "data": {
            "total_requests": total,
            "successful_requests": successful,
            "average_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "average_cost": round(sum(costs) / len(costs), 6) if costs else None,
            "average_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
            "escalation_rate": round(escalations / total, 4) if total else None,
            "complexity_distribution": complexity_dist,
            "strategy_distribution": strategy_dist,
            "provider_distribution": provider_dist,
        },
    }


@router.get("/timeseries")
async def get_timeseries(
    metric: Literal["requests", "latency", "cost", "confidence"] = Query("requests"),
    days: int = Query(7, ge=1, le=90),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    result = await db.execute(
        select(InferenceRequest)
        .where(InferenceRequest.created_at >= cutoff)
        .order_by(InferenceRequest.created_at)
    )
    requests = result.scalars().all()

    # Group by day
    from collections import defaultdict
    daily: dict[str, list] = defaultdict(list)
    for r in requests:
        day = r.created_at.strftime("%Y-%m-%d") if r.created_at else "unknown"
        if metric == "requests":
            daily[day].append(1)
        elif metric == "latency" and r.total_latency_ms is not None:
            daily[day].append(r.total_latency_ms)
        elif metric == "cost" and r.estimated_cost is not None:
            daily[day].append(r.estimated_cost)
        elif metric == "confidence" and r.confidence_score is not None:
            daily[day].append(r.confidence_score)

    series = []
    for day in sorted(daily.keys()):
        values = daily[day]
        series.append({
            "timestamp": day,
            "value": sum(values) if metric == "requests" else round(sum(values) / len(values), 4),
        })

    return {"status": "success", "data": series}


@router.get("/benchmarks")
async def list_benchmarks(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    result = await db.execute(
        select(BenchmarkRun).order_by(desc(BenchmarkRun.created_at))
    )
    runs = result.scalars().all()
    return {
        "status": "success",
        "data": [BenchmarkRunResponse.model_validate(r) for r in runs],
    }


@router.get("/benchmarks/compare")
async def compare_benchmarks(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # Get most recent fixed and adaptive runs
    for mode in ["fixed", "adaptive"]:
        result = await db.execute(
            select(BenchmarkRun)
            .where(BenchmarkRun.execution_mode == mode, BenchmarkRun.status == "completed")
            .order_by(desc(BenchmarkRun.created_at))
            .limit(1)
        )

    fixed_result = await db.execute(
        select(BenchmarkRun)
        .where(BenchmarkRun.execution_mode == "fixed", BenchmarkRun.status == "completed")
        .order_by(desc(BenchmarkRun.created_at))
        .limit(1)
    )
    fixed_run = fixed_result.scalar_one_or_none()

    adaptive_result = await db.execute(
        select(BenchmarkRun)
        .where(BenchmarkRun.execution_mode == "adaptive", BenchmarkRun.status == "completed")
        .order_by(desc(BenchmarkRun.created_at))
        .limit(1)
    )
    adaptive_run = adaptive_result.scalar_one_or_none()

    # Compute comparison metrics
    cost_savings_pct = None
    latency_diff_pct = None

    if fixed_run and adaptive_run:
        if fixed_run.average_cost and adaptive_run.average_cost and fixed_run.average_cost > 0:
            cost_savings_pct = round(
                (fixed_run.average_cost - adaptive_run.average_cost) / fixed_run.average_cost * 100, 2
            )
        if fixed_run.average_latency_ms and adaptive_run.average_latency_ms and fixed_run.average_latency_ms > 0:
            latency_diff_pct = round(
                (adaptive_run.average_latency_ms - fixed_run.average_latency_ms) / fixed_run.average_latency_ms * 100, 2
            )

    return {
        "status": "success",
        "data": {
            "fixed": BenchmarkRunResponse.model_validate(fixed_run).model_dump() if fixed_run else None,
            "adaptive": BenchmarkRunResponse.model_validate(adaptive_run).model_dump() if adaptive_run else None,
            "cost_savings_pct": cost_savings_pct,
            "latency_diff_pct": latency_diff_pct,
        },
    }


@router.post("/benchmarks/run")
async def run_benchmark(
    request: BenchmarkRunRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    from app.benchmarks.runner import BenchmarkRunner
    runner = BenchmarkRunner(db)
    benchmark_run = await runner.start(request)
    return {
        "status": "success",
        "data": BenchmarkRunResponse.model_validate(benchmark_run).model_dump(),
    }
