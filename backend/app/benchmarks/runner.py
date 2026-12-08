"""
Benchmark runner — executes a dataset through fixed or adaptive pipeline
and records comparative metrics.
"""
import uuid
import time
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import BenchmarkRun, BenchmarkResult, InferenceRequest as DBInferenceRequest
from app.schemas.analytics import BenchmarkRunRequest
from app.ai.orchestration.pipeline import run_inference
from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Built-in benchmark dataset
BENCHMARK_DATASET = [
    {"query": "What is machine learning?", "expected_contains": ["learning", "data", "algorithm"], "complexity": "LOW"},
    {"query": "What is 4587 multiplied by 923?", "expected_contains": ["4233801"], "complexity": "LOW"},
    {"query": "What is the capital of France?", "expected_contains": ["Paris"], "complexity": "LOW"},
    {"query": "Define neural network.", "expected_contains": ["neural", "network"], "complexity": "LOW"},
    {"query": "What does API stand for?", "expected_contains": ["Application Programming Interface"], "complexity": "LOW"},
    {"query": "Explain how gradient descent works.", "expected_contains": ["gradient", "loss"], "complexity": "MEDIUM"},
    {"query": "Compare SQL and NoSQL databases.", "expected_contains": ["SQL", "NoSQL"], "complexity": "MEDIUM"},
    {"query": "Explain the bias-variance trade-off.", "expected_contains": ["bias", "variance"], "complexity": "MEDIUM"},
    {"query": "How does attention mechanism work in transformers?", "expected_contains": ["attention", "transformer"], "complexity": "MEDIUM"},
    {"query": "What is the CAP theorem?", "expected_contains": ["consistency", "availability", "partition"], "complexity": "MEDIUM"},
    {"query": "Compare microservices and monolithic architectures for a financial platform.", "expected_contains": ["microservice", "monolithic"], "complexity": "HIGH"},
    {"query": "Design a scalable recommendation system for 10 million users.", "expected_contains": ["recommendation", "scalable"], "complexity": "HIGH"},
    {"query": "Explain backpropagation including chain rule and vanishing gradients.", "expected_contains": ["backpropagation", "gradient"], "complexity": "HIGH"},
    {"query": "What are the trade-offs between consistency models in distributed systems?", "expected_contains": ["consistency", "distributed"], "complexity": "HIGH"},
    {"query": "Debug this Python code: def fib(n): return fib(n-1)+fib(n-2) if n>1 else n — why is it slow for n=40?", "expected_contains": ["recursion", "memoization", "cache"], "complexity": "HIGH"},
]


def _check_quality(response: str, expected_contains: list[str]) -> float:
    """Simple keyword-based quality check. Returns 0.0–1.0."""
    if not response:
        return 0.0
    hits = sum(
        1 for keyword in expected_contains
        if keyword.lower() in response.lower()
    )
    return round(hits / len(expected_contains), 2) if expected_contains else 0.5


class BenchmarkRunner:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def start(self, request: BenchmarkRunRequest) -> BenchmarkRun:
        run_id = str(uuid.uuid4())
        benchmark_name = f"{request.execution_mode.upper()} - {request.dataset_name} - {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}"

        run = BenchmarkRun(
            id=run_id,
            benchmark_name=benchmark_name,
            execution_mode=request.execution_mode,
            dataset_name=request.dataset_name,
            status="running",
        )
        self.db.add(run)
        await self.db.commit()

        dataset = BENCHMARK_DATASET[: request.max_requests or 20]

        latencies = []
        costs = []
        tokens_list = []
        confidences = []
        successes = 0
        escalations = 0
        failures = 0
        quality_scores = []

        for item in dataset:
            try:
                # Fixed mode: force a specific model; adaptive: let router decide
                force_strategy = None
                if request.execution_mode == "fixed":
                    fixed_model = request.fixed_model or "MEDIUM_DIRECT"
                    force_strategy = fixed_model

                result = await run_inference(
                    input_text=item["query"],
                    force_strategy=force_strategy,
                )

                latency = result.get("total_latency_ms") or 0
                cost = result.get("total_cost") or 0.0
                tokens = result.get("total_tokens") or 0
                confidence = result.get("confidence_score") or 0.5
                response_text = result.get("final_response") or ""

                quality = _check_quality(response_text, item["expected_contains"])

                latencies.append(latency)
                costs.append(cost)
                tokens_list.append(tokens)
                confidences.append(confidence)
                quality_scores.append(quality)

                if result.get("status") == "success":
                    successes += 1
                else:
                    failures += 1

                if (result.get("escalation_count") or 0) > 0:
                    escalations += 1

                # Store result
                self.db.add(BenchmarkResult(
                    id=str(uuid.uuid4()),
                    benchmark_run_id=run_id,
                    input_text=item["query"],
                    expected_output=str(item["expected_contains"]),
                    actual_output=response_text[:500],
                    success=result.get("status") == "success",
                    latency_ms=latency,
                    cost=cost,
                    tokens_used=tokens,
                    quality_score=quality,
                    complexity=result.get("complexity"),
                    strategy_used=result.get("strategy"),
                ))
                await self.db.commit()

            except Exception as e:
                logger.error("Benchmark item failed", error=str(e))
                failures += 1

        # Compute aggregate stats
        total = len(dataset)
        sorted_latencies = sorted(latencies)
        p95 = sorted_latencies[int(0.95 * len(sorted_latencies)) - 1] if sorted_latencies else None
        avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else None
        avg_cost = round(sum(costs) / len(costs), 6) if costs else None
        avg_confidence = round(sum(confidences) / len(confidences), 4) if confidences else None
        avg_quality = round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else None

        run.total_requests = total
        run.successful_requests = successes
        run.average_latency_ms = avg_latency
        run.p95_latency_ms = p95
        run.average_cost = avg_cost
        run.total_tokens = sum(tokens_list)
        run.average_confidence = avg_confidence
        run.quality_score = avg_quality
        run.escalation_rate = round(escalations / total, 4) if total else None
        run.failure_rate = round(failures / total, 4) if total else None
        run.status = "completed"

        await self.db.commit()
        await self.db.refresh(run)
        return run
